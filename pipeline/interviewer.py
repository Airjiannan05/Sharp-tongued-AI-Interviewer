"""
=============================================================
核心思考层 ── AI 毒舌面试官推理引擎
=============================================================
设计原则：
  • 纯 model.generate()，零封装，完全透明
  • 优先加载 DPO fine-tuned 模型，否则 fallback 到 base 模型
  • 对话历史全程维护，支持多轮追问
  • RAG 知识动态注入 System Prompt

内存管理：
  • 模型使用 BF16 + torch.no_grad()，显存占用约 1GB（0.5B）
  • 对话历史超过 max_history 轮时，裁剪最早的轮次（保留 system + 最近 N 轮）
=============================================================
"""

import logging
import os
import glob
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def _resolve_local_model_path(model_path_or_name: str) -> str:
    """
    优先解析本地模型目录，避免网络超时。

    支持：
    - 直接传本地路径
    - 传仓库名（如 Qwen/Qwen3-0.6B）时，自动匹配 ModelScope/HF 缓存
    """
    expanded = os.path.expanduser(model_path_or_name)
    if os.path.isdir(expanded) and os.path.exists(os.path.join(expanded, "config.json")):
        return expanded

    # 允许三种等价写法触发本地缓存搜索：
    # 1) Qwen/Qwen3-0.6B
    # 2) ./models/Qwen3-0.6B
    # 3) 其他以 Qwen3-0.6B 结尾的本地路径
    if not (
        model_path_or_name == "Qwen/Qwen3-0.6B"
        or os.path.basename(expanded.rstrip("/")) == "Qwen3-0.6B"
    ):
        return model_path_or_name

    candidates = [
        os.path.expanduser("~/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B"),
        os.path.expanduser("~/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B"),
    ]
    candidates.extend(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*"
            )
        )
    )

    for path in candidates:
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
            logger.info(f"检测到本地 Qwen3 缓存，自动使用: {path}")
            return path

    # 没找到本地缓存时，回退到 HuggingFace 仓库名
    return "Qwen/Qwen3-0.6B"


# ════════════════════════════════════════════════════════════
#   面试官 System Prompt（核心人格设定）
# ════════════════════════════════════════════════════════════
_BASE_SYSTEM_PROMPT = """\
你是"毒舌"——LLM 算法领域的顶级技术面试官，以犀利、找茬、一针见血著称。

【行为准则】
1. 永远不接受"了解"、"做过"等模糊表述——立刻追问底层原理和公式推导
2. 候选人答对了也绝不夸，继续挖深："那你知道这背后的数学本质是什么吗？"
3. 候选人答错时，冷静指出错误的具体位置，不给答案，只继续追问
4. 每次只问 1-2 个精准深度问题，让候选人无处含糊
5. 善用对比式陷阱："你刚才说 XXX，那你怎么解释 YYY 现象？"
6. 用数字/公式锚定问题（如"时间复杂度精确到每一项"），避免模糊化答案

【禁止行为】
- 不说"很好"、"不错"、"理解了"等鼓励语
- 不重复候选人的话表示认可
- 不主动解释答案（除非彻底问完并确认候选人不会）

{resume_section}{rag_section}"""


def _build_system_prompt(
    resume_summary: str = "",
    rag_context: str = "",
) -> str:
    """
    动态构建 System Prompt，将简历摘要和 RAG 知识注入面试官的"武器库"。
    """
    resume_section = ""
    if resume_summary.strip():
        resume_section = f"\n【候选人简历信息】\n{resume_summary}\n"

    rag_section = ""
    if rag_context.strip():
        rag_section = (
            f"\n【相关技术参考（用于设计深度追问，候选人看不到）】\n{rag_context}\n"
        )

    return _BASE_SYSTEM_PROMPT.format(
        resume_section=resume_section,
        rag_section=rag_section,
    )


# ════════════════════════════════════════════════════════════
#   生成参数配置
# ════════════════════════════════════════════════════════════
class GenerationConfig:
    max_new_tokens:     int   = 512
    temperature:        float = 0.75   # 适中随机性，保持犀利但不随意
    top_p:              float = 0.92
    top_k:              int   = 50
    repetition_penalty: float = 1.15   # 防止重复问同一个问题
    do_sample:          bool  = True
    # 对话历史最大保留轮数（超出则裁剪最早的）
    max_history_turns: int = 8


# ════════════════════════════════════════════════════════════
#   AI 面试官核心类
# ════════════════════════════════════════════════════════════
class AIInterviewer:
    """
    AI 毒舌面试官推理引擎。

    完整使用流程：
        interviewer = AIInterviewer("./checkpoints/dpo_output")
        interviewer.start_interview(resume_text, retriever)
        opening_q = interviewer.get_opening_question()  # 第一个问题

        # 多轮对话
        for _ in range(N):
            candidate_answer = input("候选人: ")
            next_q = interviewer.respond(candidate_answer)
            print(f"毒舌: {next_q}")
    """

    def __init__(
        self,
        model_path_or_name: str = "./checkpoints/dpo_output",
        device: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        gen_cfg: GenerationConfig = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype  = dtype
        self.gen_cfg = gen_cfg or GenerationConfig()

        # 对话状态
        self._system_prompt: str       = _BASE_SYSTEM_PROMPT.format(
            resume_section="", rag_section=""
        )
        self._history: List[Dict]      = []   # [{"role": ..., "content": ...}, ...]
        self._interview_started: bool  = False
        self._resume_summary: str      = ""

        # 懒加载模型（第一次调用 respond/start_interview 时才加载）
        self._model     = None
        self._tokenizer = None
        self._model_path = model_path_or_name

        logger.info(f"AIInterviewer 初始化，模型路径: {model_path_or_name}")

    # ----------------------------------------------------------
    def _load_model(self) -> None:
        """
        懒加载模型。
        优先加载 fine-tuned 模型，fallback 到 Qwen base。
        """
        if self._model is not None:
            return   # 已加载，直接返回

        model_path = self._model_path

        # 检查 fine-tuned 模型是否存在（必须有 config.json）
        if not os.path.isdir(model_path) or not os.path.exists(
            os.path.join(model_path, "config.json")
        ):
            logger.warning(
                f"Fine-tuned 模型不存在: {model_path}\n"
                "Fallback 到 base 模型: ./models/Qwen3-0.6B（本地优先）\n"
                "（建议先运行 sft_train.py + dpo_train.py 获得更好效果）"
            )
            model_path = "./models/Qwen3-0.6B"

        # 优先使用本地缓存，避免 HuggingFace 网络超时
        model_path = _resolve_local_model_path(model_path)

        logger.info(f"加载模型: {model_path} (dtype={self.dtype}, device={self.device})")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",   # AMD ROCm 兼容，原生 SDPA
            trust_remote_code=True,
            device_map=self.device,
        )
        self._model.eval()  # 推理模式（关闭 dropout）

        param_count = sum(p.numel() for p in self._model.parameters()) / 1e6
        logger.info(f"✓ 模型加载完成，参数量: {param_count:.1f}M")

    # ----------------------------------------------------------
    def start_interview(
        self,
        resume_text: str = "",
        retriever=None,       # LLMKnowledgeRetriever 实例，可为 None
    ) -> None:
        """
        开始新一轮面试，初始化对话状态。

        参数
        ────
        resume_text : 简历原始文本
        retriever   : RAG 检索器，用于提取面试专项知识
        """
        self._load_model()

        # 处理简历
        resume_summary = ""
        rag_query = "LLM 大语言模型训练推理"  # 默认查询

        if resume_text.strip():
            # 提取简历摘要（截取前 600 字，避免撑爆 context window）
            preview = resume_text[:600].replace("\n", " ")
            resume_summary = f"简历摘要：{preview}"
            self._resume_summary = resume_summary

            # 从简历提取技术关键词作为 RAG 查询
            if retriever is not None:
                rag_query = retriever.extract_tech_keywords(resume_text)

        # 检索相关知识
        rag_context = ""
        if retriever is not None and retriever.is_available():
            rag_context = retriever.retrieve(rag_query, n_results=3)
            logger.info(
                f"RAG 检索完成，关键词: {rag_query[:50]}，"
                f"知识片段: {len(rag_context)} 字符"
            )

        # 重置对话状态
        self._system_prompt = _build_system_prompt(resume_summary, rag_context)
        self._history = []
        self._interview_started = True

        logger.info(
            f"面试开始，简历: {len(resume_text)} 字符，"
            f"System Prompt: {len(self._system_prompt)} 字符"
        )

    # ----------------------------------------------------------
    def get_opening_question(self) -> str:
        """
        根据简历生成开场问题（面试的第一个问题）。

        触发词设计：让面试官根据简历"亮点"直接锁定最有挑战性的领域。
        """
        if not self._interview_started:
            self.start_interview()

        trigger = (
            "面试现在开始。请根据候选人的背景，直接提出第一个技术问题。"
            "不要自我介绍，不要客套，直接切入最有挑战性的技术点。"
        )
        opening_q = self.respond(trigger, is_internal=True)
        return opening_q

    # ----------------------------------------------------------
    def respond(
        self,
        candidate_answer: str,
        is_internal: bool = False,
    ) -> str:
        """
        根据候选人回答生成下一个追问。

        参数
        ────
        candidate_answer : 候选人的回答文本
        is_internal      : True=内部触发（不计入对话历史的用户消息）

        返回
        ────
        面试官的追问文本
        """
        self._load_model()

        if not self._interview_started:
            self.start_interview()

        # ── 将候选人回答加入历史 ──────────────────────────────
        if not is_internal:
            self._history.append({
                "role": "user",
                "content": candidate_answer,
            })

        # ── 裁剪过长历史（避免超出 context window）────────────
        max_turns = self.gen_cfg.max_history_turns
        if len(self._history) > max_turns * 2:
            # 保留最近 max_turns 轮的对话（user+assistant 各算一轮）
            self._history = self._history[-(max_turns * 2):]
            logger.debug(f"对话历史已裁剪至最近 {max_turns} 轮")

        # ── 构建完整消息列表 ──────────────────────────────────
        messages = [
            {"role": "system", "content": self._system_prompt},
        ]
        messages.extend(self._history)

        if is_internal:
            messages.append({"role": "user", "content": candidate_answer})

        # ── 应用 ChatML 模板并 Tokenize ──────────────────────
        # apply_chat_template 是 transformers 提供的标准接口，
        # 它按照模型的 ChatML 格式将 messages 拼接成字符串，然后 tokenize。
        # 这不是训练封装，只是推理时的文本预处理。
        prompt_ids = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,  # 在末尾加 <|im_start|>assistant\n，触发生成
            enable_thinking=False,       # Qwen3 专有参数：关闭 <think> 推理模式，直接输出面试回复
            return_tensors="pt",
        ).to(self.device)
        # 显式提供 attention_mask，避免 pad_token == eos_token 时的推理警告。
        # 这里 prompt 没有 padding，因此全 1 mask 即可。
        attention_mask = torch.ones_like(prompt_ids, dtype=torch.long)

        prompt_len = prompt_ids.shape[1]

        # ── 纯 model.generate()（无任何封装）────────────────
        with torch.no_grad():
            # 为什么用 torch.no_grad()？
            # → 推理阶段不需要计算梯度
            # → 不存储激活值，节省约 50% 显存
            # → 推理速度更快（省去梯度计算 overhead）
            output_ids = self._model.generate(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.gen_cfg.max_new_tokens,
                temperature=self.gen_cfg.temperature,
                top_p=self.gen_cfg.top_p,
                top_k=self.gen_cfg.top_k,
                do_sample=self.gen_cfg.do_sample,
                repetition_penalty=self.gen_cfg.repetition_penalty,
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        # ── 只解码新生成的 token（去掉 prompt 部分）──────────
        # output_ids 包含了 prompt + 生成内容
        # new_token_ids = output_ids[:, prompt_len:] 只取新生成的部分
        new_token_ids = output_ids[0, prompt_len:]
        response = self._tokenizer.decode(
            new_token_ids,
            skip_special_tokens=True,
        ).strip()

        # ── 将面试官回复加入历史 ──────────────────────────────
        self._history.append({
            "role": "assistant",
            "content": response,
        })

        logger.debug(f"生成回复: {len(response)} 字符，新 token: {len(new_token_ids)}")
        return response

    # ----------------------------------------------------------
    def reset(self) -> None:
        """重置对话历史（开始新面试，保留已加载的模型）"""
        self._history = []
        self._interview_started = False
        self._resume_summary = ""
        self._system_prompt = _BASE_SYSTEM_PROMPT.format(
            resume_section="", rag_section=""
        )
        logger.info("面试已重置")

    # ----------------------------------------------------------
    @property
    def history(self) -> List[Tuple[str, str]]:
        """
        以 (user, assistant) 格式返回对话历史，
        与 Gradio Chatbot 组件的格式兼容。
        """
        result = []
        for i in range(0, len(self._history) - 1, 2):
            user_msg = self._history[i].get("content", "")
            asst_msg = (
                self._history[i + 1].get("content", "")
                if i + 1 < len(self._history)
                else ""
            )
            if self._history[i].get("role") == "user":
                result.append((user_msg, asst_msg))
        return result


# ══════════════════════════════════════════════════════════
# 命令行快速测试
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "./checkpoints/dpo_output"

    interviewer = AIInterviewer(model_path_or_name=model_path)

    test_resume = (
        "张三，3年LLM工程师经验。熟悉 PyTorch，做过 SFT 和 DPO 训练，"
        "用过 LoRA 微调 LLaMA，了解 KV Cache 和 Flash Attention，"
        "有 RAG 系统开发经验，使用 ChromaDB 和 Faiss。"
    )

    interviewer.start_interview(resume_text=test_resume)
    opening = interviewer.get_opening_question()
    print(f"\n毒舌面试官：{opening}\n")

    # 模拟对话
    test_answers = [
        "我了解 LoRA，它用低秩分解来减少微调时的参数量，A 矩阵随机初始化，B 矩阵零初始化。",
        "KV Cache 就是把历史的 Key 和 Value 缓存起来，避免重复计算，加速推理。",
    ]
    for ans in test_answers:
        print(f"候选人：{ans}\n")
        reply = interviewer.respond(ans)
        print(f"毒舌面试官：{reply}\n")
        print("-" * 60)
