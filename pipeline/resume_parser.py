"""
=============================================================
多模态感知层 ── 简历解析模块
=============================================================
功能：
  1. parse_resume_pdf()  : 用 PyMuPDF 解析 PDF，提取纯文本
  2. extract_tech_summary(): 提取技术栈关键信息，用于 RAG 查询
=============================================================
"""

import logging
import re
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

# LLM/ML 领域技术关键词（用于从简历文本中提取重点）
_TECH_KEYWORDS = [
    # LLM 模型
    "Transformer", "BERT", "GPT", "LLaMA", "Llama", "Qwen", "ChatGLM",
    "Baichuan", "Mistral", "Mixtral", "Falcon", "Gemma", "Phi",
    # 训练方法
    "SFT", "RLHF", "PPO", "DPO", "GRPO", "LoRA", "QLoRA", "PEFT",
    "指令微调", "偏好优化", "强化学习", "监督微调",
    # 推理优化
    "vLLM", "TensorRT-LLM", "量化", "Quantization", "INT8", "INT4",
    "GPTQ", "AWQ", "Flash Attention", "KV Cache", "Speculative",
    # 知识增强
    "RAG", "向量数据库", "ChromaDB", "Faiss", "Pinecone", "Milvus",
    "Embedding", "检索增强",
    # 框架工具
    "PyTorch", "TensorFlow", "JAX", "DeepSpeed", "Megatron",
    "Hugging Face", "HuggingFace", "transformers",
    # 评测
    "MMLU", "HumanEval", "HELM", "BenchMark", "Perplexity",
    # 其他技能
    "多模态", "Multimodal", "Vision", "CLIP", "Stable Diffusion",
    "强化学习", "Agent", "Tool Use", "Function Calling",
]


def parse_resume_pdf(pdf_path: str) -> str:
    """
    使用 PyMuPDF（fitz）解析 PDF 简历，提取纯文本。

    参数
    ────
    pdf_path : str，PDF 文件路径

    返回
    ────
    提取的纯文本字符串（保留段落结构）

    注意
    ────
    PyMuPDF 导入名为 fitz（历史原因）：
        import fitz
    """
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(pdf_path)
        pages_text: List[str] = []

        for page_num, page in enumerate(doc, start=1):
            # get_text("text") 提取纯文本，保留换行符
            # get_text("blocks") 可以获取文本块位置信息，这里不需要
            text = page.get_text("text")
            if text.strip():
                pages_text.append(f"[第 {page_num} 页]\n{text}")

        doc.close()

        full_text = "\n".join(pages_text)
        # 清理多余空行
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)

        logger.info(f"简历解析完成: {pdf_path}，共 {len(full_text)} 字符")
        return full_text.strip()

    except ImportError:
        logger.error("PyMuPDF 未安装，请运行: pip install pymupdf")
        return "无法解析 PDF（PyMuPDF 未安装）"
    except FileNotFoundError:
        logger.error(f"文件不存在: {pdf_path}")
        return f"文件不存在: {pdf_path}"
    except Exception as e:
        logger.error(f"PDF 解析失败: {e}")
        return f"PDF 解析失败: {e}"


def parse_resume_text(text_content: str) -> str:
    """解析纯文本格式的简历（备用，支持 .txt / .md）"""
    cleaned = re.sub(r"\n{3,}", "\n\n", text_content)
    return cleaned.strip()


def extract_tech_summary(resume_text: str) -> Tuple[List[str], str]:
    """
    从简历文本中提取技术关键词和简要摘要。

    返回
    ────
    (found_keywords, summary_markdown)

    found_keywords : 命中的技术关键词列表（用于 RAG 查询）
    summary_markdown : 格式化的技术栈摘要（插入 System Prompt）
    """
    # 查找命中的关键词（不区分大小写）
    found: List[str] = []
    text_lower = resume_text.lower()
    for kw in _TECH_KEYWORDS:
        if kw.lower() in text_lower and kw not in found:
            found.append(kw)

    # 提取工作经历年数（启发式）
    year_patterns = [
        r"(\d+)\s*年.*经验",
        r"(\d+)\s*years?\s*of\s*experience",
        r"工作年限[：:]\s*(\d+)",
    ]
    experience_years = None
    for pat in year_patterns:
        m = re.search(pat, resume_text, re.IGNORECASE)
        if m:
            experience_years = int(m.group(1))
            break

    # 构建简要摘要
    lines = []
    if experience_years:
        lines.append(f"- 工作经验：约 {experience_years} 年")
    if found:
        lines.append(f"- 技术栈（命中关键词）：{', '.join(found[:20])}")
    else:
        lines.append("- 技术栈：未从简历中识别到明确的 LLM 技术关键词")

    # 截取简历前 800 字作为上下文（太长会撑爆 context window）
    preview = resume_text[:800].replace("\n", " ")
    lines.append(f"- 简历摘要（前 800 字）：{preview}")

    summary = "\n".join(lines)
    return found, summary


# ══════════════════════════════════════════════════════════
# 快速测试
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python pipeline/resume_parser.py <简历.pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    text = parse_resume_pdf(pdf_path)
    keywords, summary = extract_tech_summary(text)

    print("=" * 60)
    print("提取的技术关键词：")
    print(", ".join(keywords) if keywords else "（未发现）")
    print("\n技术栈摘要：")
    print(summary)
