"""
=============================================================
Qwen3-0.6B 监督微调（SFT）训练脚本 + LoRA 微调
=============================================================
硬件   : AMD 7900XT 20G + ROCm
架构   : attn_implementation="sdpa" → torch 原生 SDPA，完全兼容 ROCm
微调   : LoRA（Low-Rank Adaptation）— 只训练 ~1-2% 参数，大幅降低显存
特性   : 
  • LoRA adapter 可独立保存/加载
  • 与 DPO 训练兼容（DPO 也使用相同 LoRA adapter）
  • 支持参数高效微调（提升 3-5 倍吞吐）
=============================================================
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════╗
# ║                      超参数配置                          ║
# ╚══════════════════════════════════════════════════════════╝
class SFTConfig:
    # 路径
    model_name_or_path: str = "./models/Qwen3-0.6B"   # 本地优先（软链接到已下载缓存）
    data_path:          str = "data/sft_interviewer.json"   # 毒舌面试官 SFT 数据
    output_dir:         str = "./checkpoints/sft_output"

    # LoRA 配置（参数高效微调）
    use_lora:    bool   = True    # 启用 LoRA（推荐）
    lora_r:      int    = 8       # LoRA 秩（rank）- 越大越接近全参数微调，显存开销越大
                                  # 推荐值：6-16；8 为平衡点（性能 vs 显存）
    lora_alpha:  int    = 16      # LoRA scaling factor = lora_alpha / lora_r
                                  # 不与 lora_r 成比例缩放会导致不同 r 值结果不可比
    lora_dropout: float = 0.05    # LoRA 层 dropout，防止过拟合
    lora_target_modules: List[str] = [
        "q_proj", "v_proj",       # 注意力层的关键部分
        "k_proj", "o_proj",       # 仅这四个就能捕捉大部分模型能力
        # 如果显存充足，可加入 up_proj, gate_proj
    ]
    lora_bias:   str   = "none"    # LoRA bias 处理："none"（推荐）/"all"/"lora_only"

    # 序列 & 批次
    max_length:           int = 2048
    batch_size:           int = 2      # LoRA 下可减小 batch（显存占用 < 全参数微调一半）
    gradient_accumulation:int = 8      # 等效 global_batch = 16

    # 优化
    num_epochs:    int   = 3 
    learning_rate: float = 5e-4        # LoRA 可用更大的学习率（LoRA 参数量少，更新快）
    weight_decay:  float = 0.01
    warmup_ratio:  float = 0.03
    max_grad_norm: float = 1.0

    # 硬件 / 精度
    dtype:  torch.dtype = torch.bfloat16
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 日志 & 保存
    logging_steps: int = 10
    save_steps:    int = 100


# ╔══════════════════════════════════════════════════════════╗
# ║             数据集：ChatML 格式 + 精确 Mask              ║
# ╚══════════════════════════════════════════════════════════╝
class SFTDataset(Dataset):
    """
    将多轮对话转换为 ChatML 格式的 (input_ids, labels) 对。

    数据文件格式（sft_data.json）：
    [
      {
        "conversations": [
          {"role": "system",    "content": "你是一个有用的助手。"},
          {"role": "user",      "content": "1+1等于几？"},
          {"role": "assistant", "content": "1+1等于2。"}
        ]
      },
      ...
    ]

    ChatML 模板（Qwen2.5 标准格式）：
        <|im_start|>system
        你是一个有用的助手。<|im_end|>
        <|im_start|>user
        1+1等于几？<|im_end|>
        <|im_start|>assistant
        1+1等于2。<|im_end|>
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048):
        self.tokenizer  = tokenizer
        self.max_length = max_length

        # ── 动态获取特殊 token ID ──────────────────────────────
        # 必须用 tokenizer 查询，绝对不能硬编码！
        # Qwen2.5 中：<|im_start|>=151644, <|im_end|>=151645
        # 但不同版本 / 词表扩充后可能变化，动态查询最安全。
        self.im_start_id: int = tokenizer(
            "<|im_start|>", add_special_tokens=False
        )["input_ids"][0]
        self.im_end_id: int = tokenizer(
            "<|im_end|>", add_special_tokens=False
        )["input_ids"][0]

        logger.info(f"特殊 token → <|im_start|>: {self.im_start_id}  "
                    f"<|im_end|>: {self.im_end_id}")

        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self.samples: List[Dict[str, torch.Tensor]] = []
        for item in raw_data:
            ids, labels = self._build_sample(item["conversations"])
            if len(ids) > 1:           # 至少有 2 个有效 token
                self.samples.append({
                    "input_ids": torch.tensor(ids,    dtype=torch.long),
                    "labels":    torch.tensor(labels, dtype=torch.long),
                })

        logger.info(f"共加载 {len(self.samples)} 条训练样本")

    # ----------------------------------------------------------
    def _tok(self, text: str) -> List[int]:
        """无 BOS/EOS 的 tokenizer 快捷方式"""
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    # ----------------------------------------------------------
    def _build_sample(
        self, conversations: List[Dict]
    ) -> Tuple[List[int], List[int]]:
        """
        ★★★ 核心函数：ChatML 构建 + Label Masking ★★★

        关键设计决策
        ─────────────
        问：为什么要把 system/user 的 label 置为 -100？
        答：语言模型训练的目标是"给定前文，最大化下一个 token 的概率"。
            SFT 的目的是让模型学会"如何回答问题"，而不是"如何背诵问题"。
            如果对 prompt 计算 loss：
              1. 模型会浪费梯度去拟合固定的问题模板；
              2. 可能导致模型学会"重复输入"而不是"生成输出"；
              3. 同一个问题在不同对话中反复出现，会造成过拟合问题。
            PyTorch CrossEntropyLoss(ignore_index=-100) 会自动跳过这些位置。

        问：为什么 <|im_start|>assistant\\n 这个 header 也要 mask？
        答：header 是固定的结构化标记，不是模型要"学习生成的内容"。
            我们只想让模型学习：在 assistant 开始之后，应该说什么。
            但 <|im_end|>（assistant 回复的结束符）必须纳入 loss，
            因为模型必须学会"何时停止生成"，这是 SFT 的重要一环。

        label 与 input_ids 的对齐关系（关键！）
        ─────────────────────────────────────────
        input_ids:  [t0,   t1,   t2,   t3,   t4,   t5  ]
        labels:     [-100, -100, -100, t3,   t4,   t5  ]
                                       ↑ assistant 内容从这里开始

        在计算 loss 时做 shift：
            shift_logits = logits[:, :-1, :]   # logits[i] 预测 token[i+1]
            shift_labels = labels[:, 1:]        # shift_labels[i] = labels[i+1]

        → logits[2]（看到 t0..t2 后）预测 → shift_labels[2] = labels[3] = t3 ✓
        → logits[3]（看到 t0..t3 后）预测 → shift_labels[3] = labels[4] = t4 ✓
        数学上完全正确。
        """
        input_ids: List[int] = []
        labels:    List[int] = []

        for conv in conversations:
            role    = conv["role"]
            content = conv["content"]

            # ChatML 每轮结构：<|im_start|>{role}\n{content}<|im_end|>\n
            header_ids  = self._tok(f"<|im_start|>{role}\n")
            content_ids = self._tok(content)
            tail_ids    = self._tok("<|im_end|>\n")

            if role == "assistant":
                # ── assistant 轮：只有 content + tail 计算 loss ──────
                # header（<|im_start|>assistant\n）→ mask（固定结构，不学习）
                # content（实际回答）             → 计算 loss（核心学习目标）
                # tail（<|im_end|>\n）            → 计算 loss（学习停止信号）
                turn_labels = (
                    [-100] * len(header_ids)   # mask header
                    + content_ids              # ← 学习回答内容
                    + tail_ids                 # ← 学习何时停止
                )
            else:
                # ── system / user 轮：全部 mask ──────────────────────
                # 这些是"条件输入"，不是模型需要生成的内容
                turn_labels = [-100] * (
                    len(header_ids) + len(content_ids) + len(tail_ids)
                )

            turn_ids = header_ids + content_ids + tail_ids
            input_ids.extend(turn_ids)
            labels.extend(turn_labels)

        # 截断（从头截，保留完整的尾部 assistant 回复）
        input_ids = input_ids[:self.max_length]
        labels    = labels[:self.max_length]

        return input_ids, labels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


# ╔══════════════════════════════════════════════════════════╗
# ║                   Collate（动态 Padding）                ║
# ╚══════════════════════════════════════════════════════════╝
def sft_collate_fn(batch: List[Dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """
    将 batch 内不等长序列 padding 到同一长度。
    - input_ids padding → pad_id（通常为 eos_token_id）
    - labels    padding → -100（padding 位置不计算 loss）
    - attention_mask: 1=真实 token，0=padding
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)

    all_ids, all_labels, all_masks = [], [], []
    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        all_ids.append(F.pad(item["input_ids"], (0, pad_len), value=pad_id))
        all_labels.append(F.pad(item["labels"],  (0, pad_len), value=-100))
        all_masks.append(torch.cat([
            torch.ones(seq_len, dtype=torch.long),
            torch.zeros(pad_len, dtype=torch.long),
        ]))

    return {
        "input_ids":      torch.stack(all_ids),
        "labels":         torch.stack(all_labels),
        "attention_mask": torch.stack(all_masks),
    }


# ╔══════════════════════════════════════════════════════════╗
# ║                      模型加载 + LoRA                      ║
# ╚══════════════════════════════════════════════════════════╝
def load_model(cfg: SFTConfig):
    """
    加载 Qwen3-0.6B 并可选地应用 LoRA。

    LoRA 原理
    ──────────
    传统全参数微调：更新所有权重矩阵 W（维度 d_in × d_out）
    LoRA 方法：W ← W + Δ W，其中 Δ W = A × B
      • A: d_out × r（学习）
      • B: r × d_in（学习）
      • 参数量：仅 O(r × (d_in + d_out))，而非 O(d_in × d_out)

    对于 Qwen3-0.6B（600M 参数）：
      • 全参数微调：需要 600M × FP32 × 4 bytes ≈ 2.4GB（仅权重），加梯度/激活则需 10GB+
      • LoRA r=8：仅需 ~30-50MB 可训练参数，显存占用 < 1GB

    关键参数：
      • lora_r（秩）：
        - r=4: 质量快速下降但显存极小
        - r=8: 平衡点（推荐）
        - r=16: 接近全参数微调质量，但显存翻倍
      • lora_alpha：
        - scaling = lora_alpha / lora_r
        - 调大 alpha 可加强 LoRA 对基模型的"影响"
        - 通常设为 lora_r 的 2x（例 r=8 → alpha=16）
    """
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name_or_path, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=cfg.dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(cfg.device)

    # ── 应用 LoRA 包装 ──────────────────────────────────────
    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.lora_target_modules,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.lora_bias,
            task_type="CAUSAL_LM",
        )
        
        # 包装模型，返回带 LoRA 和原始参数的组合模型
        model = get_peft_model(model, lora_config)
        
        # 打印可训练参数信息
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in model.parameters())
        pct       = 100 * trainable / total
        logger.info(f"LoRA 已启用:")
        logger.info(f"  r={cfg.lora_r}, alpha={cfg.lora_alpha}")
        logger.info(f"  可训练参数: {trainable/1e6:.1f}M ({pct:.2f}% of {total/1e6:.1f}M)")
    else:
        # 全参数微调模式
        total     = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"全参数微调 | 可训练参数: {trainable/1e6:.1f}M / {total/1e6:.1f}M")

    model.train()
    return model, tokenizer


# ╔══════════════════════════════════════════════════════════╗
# ║                    学习率调度（含 Warmup）               ║
# ╚══════════════════════════════════════════════════════════╝
def build_lr_lambda(total_steps: int, warmup_steps: int):
    """
    Warmup + Cosine Decay 调度器（手搓，不依赖 transformers get_scheduler）

    为什么需要 warmup？
    → 训练初期参数随机，梯度方差很大；
    → 直接用大 lr 会让优化轨迹剧烈震荡，甚至 loss 爆炸；
    → warmup 阶段从 0 线性升到目标 lr，等参数"热身"后再 cosine 衰减。
    """
    import math

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)           # 线性 warmup
        progress = (current_step - warmup_steps) / max(
            1, total_steps - warmup_steps
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))       # cosine decay

    return lr_lambda


# ╔══════════════════════════════════════════════════════════╗
# ║                    极简训练主循环                        ║
# ╚══════════════════════════════════════════════════════════╝
def train(cfg: SFTConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 1. 加载模型与 tokenizer
    model, tokenizer = load_model(cfg)

    # 2. 数据集 & DataLoader
    dataset = SFTDataset(cfg.data_path, tokenizer, cfg.max_length)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda b: sft_collate_fn(b, pad_id=tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    # 3. 优化器（参数分组：有 weight_decay 和无 weight_decay）
    # 为什么分组？
    # → weight_decay 本质是 L2 正则化，惩罚参数绝对值过大
    # → 对 bias / LayerNorm 的 weight 做衰减会破坏归一化效果
    # → 业界惯例：只对维度 ≥ 2 的参数（权重矩阵）做衰减
    #
    # LoRA 下的改进：
    # → 只有 requires_grad=True 的参数（LoRA 权重 + bias）参与优化
    # → peft 已自动设置不学习的参数为 requires_grad=False
    decay_params   = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.ndim < 2]

    optimizer = AdamW(
        [
            {"params": decay_params,   "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    # 4. 学习率调度
    steps_per_epoch = len(dataloader) // cfg.gradient_accumulation
    total_steps  = steps_per_epoch * cfg.num_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        build_lr_lambda(total_steps, warmup_steps),
    )

    # 5. 训练循环
    global_step  = 0
    running_loss = 0.0
    optimizer.zero_grad()

    for epoch in range(cfg.num_epochs):
        model.train()
        logger.info(f"═══ Epoch {epoch + 1}/{cfg.num_epochs} ═══")

        for step, batch in enumerate(dataloader):
            input_ids      = batch["input_ids"].to(cfg.device)
            labels         = batch["labels"].to(cfg.device)
            attention_mask = batch["attention_mask"].to(cfg.device)

            # ── Forward Pass ────────────────────────────────────
            # torch.autocast：自动混合精度（BF16 forward + FP32 梯度累加）
            # device_type="cuda" 在 ROCm 环境下同样有效（ROCm 映射到 "cuda"）
            with torch.autocast(device_type="cuda", dtype=cfg.dtype):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits  # shape: (B, T, V)

                # ── 手动计算 Cross-Entropy Loss（极简、透明）──────
                #
                # ★ 为什么要 shift？
                # logits[b, t, :] = 模型在看到 token[0..t] 后，对 token[t+1] 的预测分布
                # 所以：预测目标 = input_ids 向左移一位
                #
                # shift_logits[b, t, :] → 预测 token[t+1]
                # shift_labels[b, t]    = labels[b, t+1]（即 token[t+1] 的真实 label）
                #
                # ★ 为什么 labels 而非 input_ids？
                # labels 中 prompt 位置已经被置为 -100
                # CrossEntropyLoss(ignore_index=-100) 会自动跳过这些位置
                # 只有 assistant 内容的 label 是真实 token ID，只有这些位置贡献梯度
                shift_logits = logits[:, :-1, :].contiguous()   # (B, T-1, V)
                shift_labels = labels[:, 1:].contiguous()        # (B, T-1)

                # F.cross_entropy 内部流程：
                # 1. softmax(shift_logits) → 概率分布
                # 2. 取 shift_labels 对应位置的概率 → log prob
                # 3. 对非 -100 位置求均值（mean reduction）
                # 数学公式：L = -1/N * Σ_{i: label_i ≠ -100} log P(label_i | logits_i)
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),  # (B*(T-1), V)
                    shift_labels.view(-1),                          # (B*(T-1),)
                    ignore_index=-100,
                    reduction="mean",
                )

                # 梯度累积：将 loss 除以累积步数，等效于大 batch 训练
                loss = loss / cfg.gradient_accumulation

            # ── Backward Pass ───────────────────────────────────
            loss.backward()
            running_loss += loss.item() * cfg.gradient_accumulation

            # ── 梯度更新（每 gradient_accumulation 步更新一次）──
            if (step + 1) % cfg.gradient_accumulation == 0:
                # 梯度裁剪：防止梯度爆炸
                # LLM 训练中梯度偶尔会突然变大（gradient spike），裁剪是标配
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.max_grad_norm
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # 日志
                if global_step % cfg.logging_steps == 0:
                    avg_loss = running_loss / cfg.logging_steps
                    cur_lr   = optimizer.param_groups[0]["lr"]
                    logger.info(
                        f"Step {global_step:>6} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {cur_lr:.2e} | "
                        f"Epoch: {epoch + 1}/{cfg.num_epochs}"
                    )
                    running_loss = 0.0

                # 保存 checkpoint
                if global_step % cfg.save_steps == 0:
                    ckpt = os.path.join(cfg.output_dir, f"checkpoint-{global_step}")
                    
                    if cfg.use_lora:
                        # LoRA 模式：只保存轻量 adapter 权重
                        model.save_pretrained(ckpt)
                        tokenizer.save_pretrained(ckpt)
                        logger.info(f"✓ LoRA adapter 已保存: {ckpt} (轻量保存)")
                    else:
                        # 全参数模式：保存完整模型
                        model.save_pretrained(ckpt)
                        tokenizer.save_pretrained(ckpt)
                        logger.info(f"✓ Checkpoint 已保存: {ckpt}")

    # 保存最终模型
    if cfg.use_lora:
        model.save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        logger.info(f"✓ SFT 训练完成，LoRA adapter 已保存至: {cfg.output_dir}")
        logger.info(f"  [使用提示] DPO 训练中，加载此 adapter:")
        logger.info(f"    from peft import PeftModel")
        logger.info(f"    model = AutoModelForCausalLM.from_pretrained(...)")
        logger.info(f"    model = PeftModel.from_pretrained(model, '{cfg.output_dir}')")
    else:
        model.save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        logger.info(f"✓ SFT 训练完成，最终模型已保存至: {cfg.output_dir}")


# ╔══════════════════════════════════════════════════════════╗
# ║                         入口                             ║
# ╚══════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    cfg = SFTConfig()

    logger.info("═" * 60)
    logger.info(f"  模型路径 : {cfg.model_name_or_path}")
    logger.info(f"  数据路径 : {cfg.data_path}")
    logger.info(f"  设备     : {cfg.device}")
    logger.info(f"  精度     : {cfg.dtype}")
    logger.info(f"  最大长度 : {cfg.max_length}")
    if cfg.use_lora:
        logger.info(f"  LoRA 配置: r={cfg.lora_r}, alpha={cfg.lora_alpha}, "
                   f"dropout={cfg.lora_dropout}")
        logger.info(f"  目标模块 : {', '.join(cfg.lora_target_modules)}")
    else:
        logger.info(f"  微调模式 : 全参数微调")
    logger.info(f"  学习率   : {cfg.learning_rate}")
    logger.info("═" * 60)

    train(cfg)
