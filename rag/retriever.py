"""
=============================================================
RAG 知识检索器
=============================================================
功能：根据候选人简历中的技术关键词或对话上下文，
      从 ChromaDB 中检索最相关的 LLM 底层原理，
      作为面试官生成深度追问的知识支撑。
=============================================================
"""

import os
import glob
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


def _resolve_embed_model(embed_model: str) -> str:
    """优先使用本地 embedding 模型路径，避免联网超时。"""
    expanded = os.path.expanduser(embed_model)
    if os.path.isdir(expanded):
        return expanded

    # 仅对默认模型做本地缓存解析
    if embed_model.startswith("sentence-transformers/"):
        bare_name = embed_model.split("/", 1)[1]
    else:
        bare_name = embed_model

    if bare_name != "paraphrase-multilingual-MiniLM-L12-v2":
        return embed_model

    candidates = [
        os.path.expanduser("./models/embeddings/paraphrase-multilingual-MiniLM-L12-v2"),
        os.path.expanduser(
            "~/.cache/modelscope/hub/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ),
    ]
    candidates.extend(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/*"
            )
        )
    )

    for path in candidates:
        if os.path.isdir(path):
            logger.info(f"检测到本地 embedding 缓存，自动使用: {path}")
            return path

    return embed_model


class LLMKnowledgeRetriever:
    """
    ChromaDB 向量检索器。

    使用方式：
        retriever = LLMKnowledgeRetriever()
        context = retriever.retrieve("KV Cache LoRA 量化推理优化")
        # context 是拼接好的字符串，可以直接插入 System Prompt
    """

    def __init__(
        self,
        kb_path: str = "./rag_db",
        collection_name: str = "llm_knowledge",
        embed_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        embed_device: str = "cpu",
    ):
        try:
            import chromadb
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )

            resolved_embed_model = _resolve_embed_model(embed_model)
            self._client = chromadb.PersistentClient(path=kb_path)
            self._embed_fn = SentenceTransformerEmbeddingFunction(
                model_name=resolved_embed_model,
                device=embed_device,
            )
            self._collection = self._client.get_collection(
                name=collection_name,
                embedding_function=self._embed_fn,
            )
            self._available = True
            logger.info(
                f"✓ RAG 检索器初始化成功，知识库: {kb_path}，"
                f"共 {self._collection.count()} 条知识，"
                f"Embedding: {resolved_embed_model}"
            )

        except Exception as e:
            self._available = False
            logger.warning(f"⚠ RAG 初始化失败（将跳过知识检索）: {e}")
            logger.warning("请先运行: python rag/build_kb.py")

    # ----------------------------------------------------------
    def retrieve(
        self,
        query: str,
        n_results: int = 3,
    ) -> str:
        """
        检索与 query 最相关的知识条目。

        参数
        ──────
        query     : 检索查询，通常来自简历技术栈或候选人回答的关键词
        n_results : 返回的知识条目数量

        返回
        ──────
        拼接好的纯文本字符串，格式：
            【相关知识 1】{topic}
            {content}
            ...
        可以直接插入 System Prompt 中。
        """
        if not self._available or not query.strip():
            return ""

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(n_results, self._collection.count()),
            )

            chunks: List[str] = []
            for i, (doc, meta) in enumerate(
                zip(
                    results["documents"][0],
                    results["metadatas"][0],
                )
            ):
                topic = meta.get("topic", "")
                chunks.append(f"【参考知识 {i+1}】{topic}\n{doc}")

            return "\n\n".join(chunks)

        except Exception as e:
            logger.warning(f"RAG 检索出错: {e}")
            return ""

    # ----------------------------------------------------------
    def is_available(self) -> bool:
        return self._available

    # ----------------------------------------------------------
    def extract_tech_keywords(self, resume_text: str) -> str:
        """
        从简历文本中提取技术关键词，用于 RAG 查询。

        实现思路：基于关键词列表匹配，轻量快速，
        不需要额外的 NLP 模型。
        """
        # LLM 领域核心技术关键词词典
        TECH_KEYWORDS = [
            # 模型架构
            "Transformer", "BERT", "GPT", "T5", "LLaMA", "Mistral",
            "Qwen", "ChatGLM", "Baichuan", "Falcon", "Phi", "Gemma",
            "Mixtral", "MoE", "混合专家",
            # 注意力机制
            "Attention", "Self-Attention", "Multi-Head", "Flash Attention",
            "GQA", "MQA", "KV Cache", "稀疏注意力",
            # 训练方法
            "SFT", "RLHF", "PPO", "DPO", "GRPO", "PRO",
            "指令微调", "偏好优化", "强化学习",
            # 高效微调
            "LoRA", "QLoRA", "PEFT", "Adapter", "Prompt Tuning",
            "低秩", "参数高效",
            # 推理优化
            "量化", "Quantization", "INT8", "INT4", "GPTQ", "AWQ",
            "vLLM", "TensorRT", "Speculative Decoding", "PagedAttention",
            # 知识增强
            "RAG", "检索增强", "向量数据库", "Embedding", "ChromaDB", "Faiss",
            # 训练框架
            "PyTorch", "DeepSpeed", "Megatron", "ZeRO", "FSDP",
            "混合精度", "梯度检查点",
            # 评估
            "MMLU", "HumanEval", "BenchMark", "Perplexity",
        ]

        found = [kw for kw in TECH_KEYWORDS if kw.lower() in resume_text.lower()]
        return " ".join(found) if found else "LLM 大语言模型 Transformer"


# ══════════════════════════════════════════════════════════
# 快速测试
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    retriever = LLMKnowledgeRetriever()

    if not retriever.is_available():
        print("知识库未构建，请先运行: python rag/build_kb.py")
        sys.exit(1)

    test_queries = [
        "KV Cache 显存 推理加速",
        "DPO RLHF 偏好优化 Loss 函数",
        "LoRA 低秩 参数高效微调",
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        print("-" * 60)
        result = retriever.retrieve(q, n_results=2)
        print(result[:300] + "..." if len(result) > 300 else result)
