"""
=============================================================
Qwen3-0.6B  DPO（直接偏好优化）训练脚本 + LoRA 支持
=============================================================
论文  : Direct Preference Optimization: Your Language Model is
        Secretly a Reward Model (Rafailov et al., 2023)
风格  : 纯 PyTorch，零封装，手搓 DPO Loss 公式
硬件  : AMD 7900XT 20G + ROCm
兼容  : SFT 阶段可用 LoRA，DPO 会自动加载并继续微调
前置  : 先跑完 sft_train.py（LoRA 或全参数均可），再执行本脚本
=============================================================
"""

import os
import json
import logging
import math
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os.path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════╗
# ║                      超参数配置                          ║
# ╚══════════════════════════════════════════════════════════╝
class DPOConfig:
    # 路径（sft_output 即 SFT 训练的产出）
    sft_model_path: str = "./checkpoints/sft_output"
    data_path:      str = "data/dpo_interviewer.json"   # 毒舌面试官 DPO 数据
    output_dir:     str = "./checkpoints/dpo_output"

    # LoRA 配置（是否继续用 LoRA 微调）
    # DPO 可以在 LoRA 基础上继续用 LoRA 微调（堆叠），也可以合并后全参微调
    # 推荐：继续用 LoRA（显存节省，训练快速）
    use_lora_on_top:  bool       = True    # 是否在 LoRA 基础上继续使用 LoRA
    lora_r:           int        = 8       # 若不用 LoRA，此参数忽略
    lora_alpha:       int        = 16
    lora_dropout:     float      = 0.05
    lora_target_modules: List[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]

    # 序列长度
    max_length:        int = 2048
    max_prompt_length: int = 512   # prompt 超过此长度时截断（保留末尾上下文）

    # 批次
    # DPO 每条样本需要同时跑 chosen + rejected 两次前向传播
    # 显存压力约为 SFT 的 4-8 倍（如用 LoRA 可降至 2-4 倍）
    batch_size:           int = 1
    gradient_accumulation:int = 16   # 等效 global_batch = 16

    # 优化
    num_epochs:    int   = 1
    learning_rate: float = 5e-7    # DPO 学习率极小！防止 policy 偏离 reference 太远
    weight_decay:  float = 0.01
    warmup_ratio:  float = 0.03
    max_grad_norm: float = 1.0

    # DPO 核心超参
    beta: float = 0.1
    # β（beta）的直觉含义：
    # → β 控制 policy 可以偏离 reference 的"自由度"
    # → β 越小（如 0.01）：policy 可以大幅调整，偏好信号强，但可能灾难遗忘
    # → β 越大（如 0.5） ：policy 被约束在 reference 附近，更保守稳定
    # → 论文推荐 0.1~0.5，实践中 0.1 是常用起点

    # 硬件 / 精度
    dtype:  torch.dtype = torch.bfloat16
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 日志 & 保存
    logging_steps: int = 10
    save_steps:    int = 100


# ╔══════════════════════════════════════════════════════════╗
# ║                     DPO 数据集                           ║
# ╚══════════════════════════════════════════════════════════╝
class DPODataset(Dataset):
    """
    DPO 数据格式（dpo_data.json）：
    [
      {
        "prompt": [
          {"role": "system", "content": "你是一个有用的助手。"},
          {"role": "user",   "content": "给我讲个笑话"}
        ],
        "chosen":   {"role": "assistant", "content": "为什么程序员总戴眼镜？因为看不见 C#！"},
        "rejected": {"role": "assistant", "content": "我不知道什么笑话。"}
      },
      ...
    ]

    DPO 训练需要三元组：(prompt, chosen_response, rejected_response)
    - chosen  = 人类偏好的回答（高质量）
    - rejected = 人类不偏好的回答（低质量）
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        max_prompt_length: int = 512,
    ):
        self.tokenizer         = tokenizer
        self.max_length        = max_length
        self.max_prompt_length = max_prompt_length

        # 动态获取特殊 token ID（不可硬编码！）
        self.im_start_id: int = tokenizer(
            "<|im_start|>", add_special_tokens=False
        )["input_ids"][0]
        self.im_end_id: int = tokenizer(
            "<|im_end|>", add_special_tokens=False
        )["input_ids"][0]

        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self.samples: List[Dict[str, torch.Tensor]] = []
        for item in raw_data:
            sample = self._build_sample(
                item["prompt"], item["chosen"], item["rejected"]
            )
            if sample is not None:
                self.samples.append(sample)

        logger.info(f"共加载 {len(self.samples)} 条 DPO 训练样本")

    # ----------------------------------------------------------
    def _tok(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _tokenize_turn(self, role: str, content: str) -> List[int]:
        """将单轮对话转换为 ChatML token ids"""
        return self._tok(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    # ----------------------------------------------------------
    def _build_sample(
        self,
        prompt_convs: List[Dict],
        chosen_conv:  Dict,
        rejected_conv: Dict,
    ) -> Dict | None:
        """
        构建 DPO 三元组样本。

        存储结构设计
        ─────────────
        我们分开存储 prompt_ids 和 response_ids，并记录 prompt_len。

        为什么需要 prompt_len？
        → DPO loss 只计算"response 部分"的 log prob
        → prompt 对于 chosen 和 rejected 是完全相同的
        → 如果把 prompt 的 log prob 也算进去，两边一抵消效果相同，
          但增加了计算量和数值噪声
        → 用 prompt_len 精确切分，只在 response 位置累加 log prob

        序列结构（以 chosen 为例）：
        [... prompt tokens ...][<|im_start|>assistant\n ... chosen content ... <|im_end|>\n]
        |<── prompt_len ──────>|<──────────── response tokens ─────────────────────────>|
        """
        # 构建 prompt token ids
        prompt_ids: List[int] = []
        for conv in prompt_convs:
            prompt_ids.extend(self._tokenize_turn(conv["role"], conv["content"]))

        # 如果 prompt 太长，从末尾截断（保留最近的对话上下文）
        if len(prompt_ids) > self.max_prompt_length:
            prompt_ids = prompt_ids[-self.max_prompt_length:]

        # 构建 chosen / rejected 的 response token ids（含 <|im_start|>assistant\n 头）
        chosen_resp_ids   = self._tokenize_turn(
            chosen_conv["role"], chosen_conv["content"]
        )
        rejected_resp_ids = self._tokenize_turn(
            rejected_conv["role"], rejected_conv["content"]
        )

        prompt_len = len(prompt_ids)

        # 完整序列 = prompt + response
        chosen_ids   = (prompt_ids + chosen_resp_ids)  [:self.max_length]
        rejected_ids = (prompt_ids + rejected_resp_ids)[:self.max_length]

        # 有效性检查：response 部分不能被完全截断
        if len(chosen_ids) <= prompt_len or len(rejected_ids) <= prompt_len:
            logger.warning("样本因截断导致 response 为空，已丢弃。")
            return None

        return {
            "chosen_input_ids":   torch.tensor(chosen_ids,   dtype=torch.long),
            "rejected_input_ids": torch.tensor(rejected_ids, dtype=torch.long),
            "prompt_len":         torch.tensor(prompt_len,   dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


# ╔══════════════════════════════════════════════════════════╗
# ║               Collate（DPO 双序列 Padding）              ║
# ╚══════════════════════════════════════════════════════════╝
def dpo_collate_fn(
    batch: List[Dict], pad_id: int = 0
) -> Dict[str, torch.Tensor]:
    """对 chosen 和 rejected 序列分别做动态 padding。"""

    def _pad(seqs: List[torch.Tensor], pad_val: int):
        max_len = max(s.shape[0] for s in seqs)
        padded, masks = [], []
        for s in seqs:
            pad_len = max_len - s.shape[0]
            padded.append(F.pad(s, (0, pad_len), value=pad_val))
            masks.append(torch.cat([
                torch.ones(s.shape[0], dtype=torch.long),
                torch.zeros(pad_len,    dtype=torch.long),
            ]))
        return torch.stack(padded), torch.stack(masks)

    chosen_ids,   chosen_masks   = _pad(
        [b["chosen_input_ids"]   for b in batch], pad_id
    )
    rejected_ids, rejected_masks = _pad(
        [b["rejected_input_ids"] for b in batch], pad_id
    )
    prompt_lens = torch.stack([b["prompt_len"] for b in batch])

    return {
        "chosen_input_ids":        chosen_ids,
        "chosen_attention_mask":   chosen_masks,
        "rejected_input_ids":      rejected_ids,
        "rejected_attention_mask": rejected_masks,
        "prompt_lens":             prompt_lens,
    }


# ╔══════════════════════════════════════════════════════════╗
# ║      核心函数：提取序列的 Token-Level Log Probabilities   ║
# ╚══════════════════════════════════════════════════════════╝
def get_log_probs(
    model:          torch.nn.Module,
    input_ids:      torch.Tensor,       # (B, T)
    attention_mask: torch.Tensor,       # (B, T)
    prompt_lens:    torch.Tensor,       # (B,)  每个样本的 prompt 长度
) -> torch.Tensor:                      # 返回 (B,) response 部分的总 log prob
    """
    计算模型对序列中 response 部分每个 token 的对数概率之和。

    ★ 数学原理
    ─────────────────────────────────────────────────────────
    自回归语言模型的联合概率：
        P(x_1, ..., x_T) = Π_{t=1}^{T} P(x_t | x_1, ..., x_{t-1})

    取对数（log prob 是求和而非连乘，数值稳定）：
        log P(x) = Σ_{t=1}^{T} log P(x_t | x_{<t})

    DPO 只需要 response 部分的 log prob：
        log π(y | x_prompt) = Σ_{t=prompt_len}^{T} log P(y_t | x_prompt, y_{<t})

    ★ 关键实现细节
    ─────────────────────────────────────────────────────────
    Step 1: Shift（对齐 logits 和 target）
        logits[b, t, :]  = 模型在位置 t 对"第 t+1 个 token"的预测分布
        → 要预测 input_ids[:, 1:]（从第 2 个 token 开始），需要用 logits[:, :-1, :]

    Step 2: Log-Softmax（数值稳定的 log prob）
        直接 log(softmax(logits)) 有精度损失（exp 会上溢/下溢）
        torch.log_softmax 使用 log-sum-exp 技巧，避免数值问题

    Step 3: Gather（提取目标 token 的 log prob）
        我们不关心所有词的概率，只需要"实际出现的那个 token"的 log prob
        gather(dim=2, index=target.unsqueeze(-1)) 等价于：
            per_token_lp[b, t] = log_probs[b, t, input_ids[b, t+1]]

    Step 4: Response Mask（只保留 response 部分）
        构建 mask：prompt 位置 = 0，response 位置 = 1
        注意 shift 后的索引偏移：response 从 shift 索引 (prompt_len - 1) 开始

    Step 5: Sum（累加 log prob）
        log π(y|x) = Σ_t [log P(y_t|context) * response_mask[t]]
        加法对应概率的连乘（log 空间中乘法变加法）
    """
    # ── Step 1: Forward pass 获取 logits ──────────────────────
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits  = outputs.logits   # (B, T, V)

    # ── Step 2: Shift（对齐预测与目标）──────────────────────────
    # logits[:, :-1, :] 预测 input_ids[:, 1:] 中的每个 token
    shift_logits = logits[:, :-1, :].float()     # (B, T-1, V)  升至 FP32 避免精度损失
    shift_labels = input_ids[:, 1:]               # (B, T-1)

    # ── Step 3: Log-Softmax → 对数概率分布 ──────────────────────
    # log_softmax(x_i) = x_i - log(Σ_j exp(x_j))
    # 数值稳定：内部使用 max(x) 归一化，避免 exp 溢出
    log_probs = F.log_softmax(shift_logits, dim=-1)   # (B, T-1, V)

    # ── Step 4: Gather → 取实际 token 的 log prob ───────────────
    # 为什么用 gather 而不是直接索引？
    # → 批量操作：每个位置的目标 token 不同，无法用简单切片
    # → gather 可以批量完成"按 index 取值"操作
    #
    # 操作示意（单样本单位置）：
    #   log_probs[b, t, :]    = [-inf, -2.3, -0.5, -3.1, ...]  (V 维向量)
    #   shift_labels[b, t]    = 2                                (目标 token id)
    #   结果                  = log_probs[b, t, 2] = -0.5       ✓
    per_token_log_probs = torch.gather(
        log_probs,
        dim=2,
        index=shift_labels.unsqueeze(-1),   # (B, T-1, 1)
    ).squeeze(-1)                            # (B, T-1)

    # ── Step 5: 构建 Response Mask ───────────────────────────────
    #
    # 索引对应关系（以一个具体例子说明）：
    #
    # 原始序列: [A, B, C,   D,    E,    F  ]
    # 索引:     [0, 1, 2,   3,    4,    5  ]   T=6
    #            ↑─ prompt(len=3) ─↑  ↑─ response ─↑
    #
    # shift 后:
    # shift_labels: [B, C, D, E, F]       （= input_ids[1:]）
    # 索引:          [0, 1, 2, 3, 4]      T-1=5
    #
    # 我们需要在 shift 索引 [2, 3, 4] 处计算 log prob（对应 D, E, F）
    # 即：response 在 shift 后的起始索引 = prompt_len - 1 = 3 - 1 = 2
    #
    # 直觉解释：logits[2]（看完 A,B,C 后）预测 D = 第一个 response token
    #            → 这个预测就是 policy 对 response 首 token 的 log prob ✓

    B, T_minus_1 = per_token_log_probs.shape
    device = input_ids.device

    # 初始化为全 0（全 mask）
    response_mask = torch.zeros(B, T_minus_1, device=device)

    for b in range(B):
        p_len = prompt_lens[b].item()
        # shift 后 response 起始索引 = prompt_len - 1
        # （因为 shift_labels[i] = input_ids[i+1]，所以 prompt 的最后一个 token
        #   预测 response 的第一个 token，这一步"属于" response 的计算）
        resp_start = max(0, int(p_len) - 1)
        response_mask[b, resp_start:] = 1.0

    # 同时 mask 掉 padding 位置（attention_mask=0 的 token 不是真实内容）
    shifted_attn_mask = attention_mask[:, 1:].float()   # (B, T-1)
    response_mask     = response_mask * shifted_attn_mask

    # ── Step 6: 加权求和 → 序列级 log prob ──────────────────────
    # log π(y|x) = Σ_t log P(y_t|context) * response_mask[t]
    # 只有 response mask=1 的位置才贡献到最终的 log prob
    sequence_log_probs = (per_token_log_probs * response_mask).sum(dim=-1)  # (B,)

    return sequence_log_probs


# ╔══════════════════════════════════════════════════════════╗
# ║                  手搓 DPO Loss 公式                      ║
# ╚══════════════════════════════════════════════════════════╝
def dpo_loss(
    policy_chosen_logps:   torch.Tensor,   # π_θ(y_w | x)  的 log prob，(B,)
    policy_rejected_logps: torch.Tensor,   # π_θ(y_l | x)  的 log prob，(B,)
    ref_chosen_logps:      torch.Tensor,   # π_ref(y_w | x) 的 log prob，(B,)
    ref_rejected_logps:    torch.Tensor,   # π_ref(y_l | x) 的 log prob，(B,)
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    直接偏好优化（DPO）损失函数——纯手搓，不调包。

    ★ 数学推导全过程
    ═══════════════════════════════════════════════════════════

    背景：RLHF 的目标函数
    ─────────────────────
    RLHF 在 KL 约束下最大化奖励：
        max_π  E[r(x, y)] - β * KL[π(·|x) || π_ref(·|x)]

    其最优解具有以下形式（Ziegler et al., 2019）：
        π*(y|x) ∝ π_ref(y|x) * exp(r(x,y) / β)

    从这个最优解反推奖励函数（DPO 的关键洞见）：
        r*(x, y) = β * log[π*(y|x) / π_ref(y|x)] + β * log Z(x)
                        ↑ 这就是 DPO 定义的"隐式奖励"

    其中 Z(x) 是不依赖 y 的归一化常数（在偏好对之间会消去）。

    代入 Bradley-Terry 偏好模型：
        P(y_w ≻ y_l | x) = σ(r*(x, y_w) - r*(x, y_l))

    消去 Z(x)，得到 DPO 目标函数：
        L_DPO = -E[ log σ( β*(log[π_θ(y_w|x)/π_ref(y_w|x)]
                              - log[π_θ(y_l|x)/π_ref(y_l|x)]) ) ]

    ★ 代码实现
    ─────────────────────────────────────────────────────────
    Step 1: 计算对数概率比（Log Ratio）
        log[π_θ(y|x) / π_ref(y|x)] = log π_θ(y|x) - log π_ref(y|x)

        为什么用"比值"而非绝对概率？
        → 防止模型"作弊"：把所有 token 的概率都堆到极端值
        → 比值衡量的是"相对于 reference，policy 对这个回答的改变程度"
        → reference 起到 KL 约束的作用，让 policy 不会忘记原有能力

    Step 2: 计算 margin（偏好差距）
        margin = β * (chosen_log_ratio - rejected_log_ratio)

        margin > 0：policy 相对 reference，更偏向 chosen → 好
        margin < 0：policy 相对 reference，更偏向 rejected → 需要纠正

    Step 3: DPO Loss = -log(σ(margin))
        等价于：log(1 + exp(-margin))  [softplus 形式]

        为什么是 -log σ？
        → 来自最大似然：最大化 P(y_w ≻ y_l) 等价于最小化 -log P(y_w ≻ y_l)
        → P(y_w ≻ y_l) = σ(margin)  [Bradley-Terry 模型]
        → loss = -log σ(margin)

        使用 F.logsigmoid(margin) = log(σ(margin)) 计算（数值稳定）：
        loss = -F.logsigmoid(margin)
    """

    # ── Step 1: 对数概率比 ───────────────────────────────────────
    # 含义：相对于 reference，policy 对 chosen/rejected 的"偏好改变"
    chosen_log_ratio   = policy_chosen_logps   - ref_chosen_logps    # (B,)
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps  # (B,)

    # ── Step 2: margin（偏好差距，乘以温度参数 β）────────────────
    # β 起到"缩放"作用：β 大 → margin 大 → sigmoid 接近 0/1 → 梯度小（更保守）
    # β 小 → margin 接近 0 → sigmoid 接近 0.5 → 梯度大（更激进）
    margin = beta * (chosen_log_ratio - rejected_log_ratio)   # (B,)

    # ── Step 3: DPO Loss = -log σ(margin) ───────────────────────
    # F.logsigmoid(x) = log(1 / (1 + exp(-x)))，等价于 -log(1 + exp(-x))
    # 比直接 torch.log(torch.sigmoid(margin)) 数值更稳定
    # 特别是 margin 很大负数时，sigmoid 接近 0，log 接近 -inf，
    # 而 logsigmoid 内部用 log1p(exp(-|x|)) 技巧避免这个问题
    losses = -F.logsigmoid(margin)    # (B,)  每条样本的 DPO loss

    loss = losses.mean()              # 对 batch 取均值

    # ── 辅助监控指标（不参与梯度，detach）────────────────────────
    # chosen_reward：policy 对 chosen 回答的"隐式奖励估计"
    # rejected_reward：policy 对 rejected 回答的"隐式奖励估计"
    # reward_margin：两者之差，越大说明 policy 偏好越明确（训练越成功）
    chosen_reward   = (beta * chosen_log_ratio).detach().mean()    # scalar
    rejected_reward = (beta * rejected_log_ratio).detach().mean()  # scalar

    return loss, chosen_reward, rejected_reward


# ╔══════════════════════════════════════════════════════════╗
# ║              双模型加载：Policy + Reference              ║
# ╚══════════════════════════════════════════════════════════╝
def load_models_for_dpo(cfg: DPOConfig):
    """
    DPO 需要同时维护两个模型：

    Policy Model (π_θ)：
    ─────────────────────
    • 从 SFT checkpoint 初始化（支持 LoRA adapter）
    • requires_grad=True，参与梯度更新
    • model.train() 模式（启用 dropout 等训练特性）

    Reference Model (π_ref)：
    ─────────────────────────
    • 同样从 SFT checkpoint 初始化（和 policy 初始一致）
    • 所有参数 requires_grad=False（冻结，节省显存和计算）
    • model.eval() 模式（禁用 dropout，保证推理确定性）
    • 不需要保存，只在训练时作为"锚点"使用

    LoRA 支持：
    ──────────
    如果 SFT 用了 LoRA（adapter 存在），本函数自动检测并加载。
    DPO 可选择：
    (1) use_lora_on_top=True：在已有 LoRA 基础上继续堆叠新 LoRA
    (2) use_lora_on_top=False：合并 LoRA weights 并全参微调
    """
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.sft_model_path, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    # ── Policy Model（可训练）──────────────────────────────────
    logger.info("加载 Policy Model（可训练）...")
    policy_model = AutoModelForCausalLM.from_pretrained(
        cfg.sft_model_path,
        torch_dtype=cfg.dtype,
        attn_implementation="sdpa",   # AMD ROCm 兼容
        trust_remote_code=True,
    ).to(cfg.device)

    # 检查 SFT adapter 是否存在
    adapter_config_path = os.path.join(cfg.sft_model_path, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        logger.info("检测到 LoRA adapter，正在加载...")
        policy_model = PeftModel.from_pretrained(policy_model, cfg.sft_model_path)
        
        if cfg.use_lora_on_top:
            # DPO 继续在 LoRA 基础上使用 LoRA
            # → 效率最高，LoRA 参数可堆叠调优
            logger.info("✓ 将继续在 LoRA 基础上使用 LoRA 微调（堆叠）")
        else:
            # 合并 LoRA weights 到基模型，然后全参微调
            logger.info("合并 LoRA weights 到基模型，准备全参微调...")
            policy_model = policy_model.merge_and_unload()
    else:
        if cfg.use_lora_on_top:
            # SFT 没有用 LoRA，但 DPO 想用 LoRA
            # 此种情况下需要从头配置 LoRA（和 SFT 一样）
            logger.info("SFT 未使用 LoRA, DPO 将从头创建 LoRA...")
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                target_modules=cfg.lora_target_modules,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            policy_model = get_peft_model(policy_model, lora_config)

    policy_model.train()

    # ── Reference Model（冻结）────────────────────────────────
    logger.info("加载 Reference Model（冻结）...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        cfg.sft_model_path,
        torch_dtype=cfg.dtype,
        attn_implementation="sdpa",   # AMD ROCm 兼容
        trust_remote_code=True,
    ).to(cfg.device)

    # 检查 SFT adapter 是否存在（ref 模型也需要加载）
    if os.path.exists(adapter_config_path):
        logger.info("[REF] 加载 LoRA adapter...")
        ref_model = PeftModel.from_pretrained(ref_model, cfg.sft_model_path)
        if not cfg.use_lora_on_top:
            # ref 也合并以保持一致性
            ref_model = ref_model.merge_and_unload()

    # ★ 冻结 Reference Model 的所有参数
    # requires_grad=False → PyTorch 不为这些参数分配梯度缓冲区
    # → 前向传播正常，反向传播不会为 ref_model 计算梯度
    # → 可节省显存（梯度不存储）
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    policy_trainable = sum(
        p.numel() for p in policy_model.parameters() if p.requires_grad
    )
    ref_total = sum(p.numel() for p in ref_model.parameters())
    logger.info(f"Policy 可训练参数: {policy_trainable / 1e6:.1f}M")
    logger.info(f"Reference 冻结参数: {ref_total / 1e6:.1f}M")

    return policy_model, ref_model, tokenizer


# ╔══════════════════════════════════════════════════════════╗
# ║                   学习率调度（含 Warmup）                ║
# ╚══════════════════════════════════════════════════════════╝
def build_lr_lambda(total_steps: int, warmup_steps: int):
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(
            1, total_steps - warmup_steps
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


# ╔══════════════════════════════════════════════════════════╗
# ║                    DPO 训练主循环                        ║
# ╚══════════════════════════════════════════════════════════╝
def train(cfg: DPOConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 1. 加载双模型
    policy_model, ref_model, tokenizer = load_models_for_dpo(cfg)

    # 2. 数据集 & DataLoader
    dataset = DPODataset(
        cfg.data_path, tokenizer, cfg.max_length, cfg.max_prompt_length
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda b: dpo_collate_fn(b, pad_id=tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    # 3. 只优化 Policy Model 的参数（Reference 已冻结）
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, policy_model.parameters()),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
        eps=1e-8,
    )

    steps_per_epoch = len(dataloader) // cfg.gradient_accumulation
    total_steps  = steps_per_epoch * cfg.num_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(total_steps, warmup_steps)
    )

    # 4. 训练循环
    global_step           = 0
    running_loss          = 0.0
    running_chosen_reward = 0.0
    running_rej_reward    = 0.0
    optimizer.zero_grad()

    for epoch in range(cfg.num_epochs):
        policy_model.train()
        logger.info(f"═══ Epoch {epoch + 1}/{cfg.num_epochs} ═══")

        for step, batch in enumerate(dataloader):
            chosen_ids   = batch["chosen_input_ids"].to(cfg.device)
            chosen_mask  = batch["chosen_attention_mask"].to(cfg.device)
            rejected_ids = batch["rejected_input_ids"].to(cfg.device)
            rej_mask     = batch["rejected_attention_mask"].to(cfg.device)
            prompt_lens  = batch["prompt_lens"].to(cfg.device)

            with torch.autocast(device_type="cuda", dtype=cfg.dtype):

                # ── Policy Log Probs（需要梯度）────────────────
                # policy_model 处于 train() 模式，梯度正常流动
                policy_chosen_logps   = get_log_probs(
                    policy_model, chosen_ids,   chosen_mask, prompt_lens
                )
                policy_rejected_logps = get_log_probs(
                    policy_model, rejected_ids, rej_mask,    prompt_lens
                )

                # ── Reference Log Probs（无梯度）───────────────
                # torch.no_grad() 防止 ref_model 的前向传播分配梯度缓冲区
                # 节省约 50% 的激活显存（不需要为反向传播保存中间值）
                with torch.no_grad():
                    ref_chosen_logps   = get_log_probs(
                        ref_model, chosen_ids,   chosen_mask, prompt_lens
                    )
                    ref_rejected_logps = get_log_probs(
                        ref_model, rejected_ids, rej_mask,    prompt_lens
                    )

                # ── DPO Loss（手搓公式）────────────────────────
                loss, chosen_reward, rej_reward = dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    ref_chosen_logps,
                    ref_rejected_logps,
                    beta=cfg.beta,
                )

                loss = loss / cfg.gradient_accumulation

            loss.backward()

            running_loss          += loss.item() * cfg.gradient_accumulation
            running_chosen_reward += chosen_reward.item()
            running_rej_reward    += rej_reward.item()

            # ── 梯度更新 ────────────────────────────────────────
            if (step + 1) % cfg.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    policy_model.parameters(), cfg.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % cfg.logging_steps == 0:
                    n    = cfg.logging_steps
                    margin = (running_chosen_reward - running_rej_reward) / n
                    logger.info(
                        f"Step {global_step:>6} | "
                        f"Loss: {running_loss/n:.4f} | "
                        f"Chosen Reward: {running_chosen_reward/n:+.4f} | "
                        f"Rejected Reward: {running_rej_reward/n:+.4f} | "
                        f"Margin: {margin:+.4f}"
                        # Margin > 0 且逐渐增大 → 训练有效的标志
                    )
                    running_loss = running_chosen_reward = running_rej_reward = 0.0

                if global_step % cfg.save_steps == 0:
                    ckpt = os.path.join(cfg.output_dir, f"checkpoint-{global_step}")
                    
                    if cfg.use_lora_on_top and hasattr(policy_model, 'save_pretrained'):
                        # LoRA 模式：保存轻量 adapter
                        policy_model.save_pretrained(ckpt)
                        tokenizer.save_pretrained(ckpt)
                        logger.info(f"✓ LoRA adapter 已保存: {ckpt}")
                    else:
                        # 全参数或合并模式：保存完整模型
                        policy_model.save_pretrained(ckpt)
                        tokenizer.save_pretrained(ckpt)
                        logger.info(f"✓ Checkpoint 已保存: {ckpt}")

    # 保存最终 Policy Model（Reference Model 不需要保存）
    if cfg.use_lora_on_top and hasattr(policy_model, 'save_pretrained'):
        policy_model.save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        logger.info(f"✓ DPO 训练完成，LoRA adapter 已保存至: {cfg.output_dir}")
    else:
        policy_model.save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        logger.info(f"✓ DPO 训练完成，最终模型已保存至: {cfg.output_dir}")


# ╔══════════════════════════════════════════════════════════╗
# ║                         入口                             ║
# ╚══════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    cfg = DPOConfig()

    logger.info("═" * 60)
    logger.info(f"  SFT 模型路径 : {cfg.sft_model_path}")
    logger.info(f"  DPO 数据路径 : {cfg.data_path}")
    logger.info(f"  beta         : {cfg.beta}")
    logger.info(f"  设备         : {cfg.device}")
    logger.info(f"  精度         : {cfg.dtype}")
    if cfg.use_lora_on_top:
        logger.info(f"  LoRA 配置    : r={cfg.lora_r}, alpha={cfg.lora_alpha}")
        logger.info(f"    (自动检测 SFT 中的 LoRA adapter，若存在则加载)")
    else:
        logger.info(f"  微调模式     : 全参数（SFT adapter 若存在则合并）")
    logger.info("═" * 60)

    train(cfg)
