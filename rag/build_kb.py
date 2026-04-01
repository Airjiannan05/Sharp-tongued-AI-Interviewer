"""
=============================================================
RAG 知识库构建脚本
=============================================================
功能：将 LLM 领域的核心技术知识写入 ChromaDB 向量数据库，
      供面试官在生成追问时检索最相关的底层原理和经典问题。

运行方式：python rag/build_kb.py
输出：    ./rag_db/（ChromaDB 持久化目录）

设计选择
──────────
• Embedding 模型：paraphrase-multilingual-MiniLM-L12-v2
  → 多语言支持（中文技术术语 + 英文专有名词混合）
  → 体积小（~120MB），运行在 CPU 上，不占 GPU 显存
  → 质量足够支撑技术文档检索任务
=============================================================
"""

import argparse
import glob
import os
import sys

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ════════════════════════════════════════════════════════════
#   LLM 领域知识库内容
#   格式：{"id": str, "topic": str, "content": str}
#   content 是面试官检索到后用于构建追问的参考资料
# ════════════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    # ────────── Attention 机制 ──────────
    {
        "id": "attn_001",
        "topic": "Self-Attention 复杂度与原理",
        "content": (
            "Self-Attention 核心公式：Attention(Q,K,V) = softmax(QKᵀ/√d_k)·V\n"
            "复杂度分析：\n"
            "  - Q,K,V 投影：各 O(nd²)，共 O(nd²)\n"
            "  - QKᵀ 矩阵乘法：O(n²d)\n"
            "  - softmax + 乘 V：O(n²d)\n"
            "  - 总体：O(nd² + n²d)，主导项取决于 n 和 d 的相对大小\n"
            "  - 空间复杂度：O(n²)（需要存储完整的 attention score 矩阵）\n"
            "长序列瓶颈：当 n>d 时 O(n²d) 主导，这是 1M+ token 上下文的核心挑战。\n"
            "深度追问方向：Flash Attention 如何突破显存瓶颈？Sparse/Linear Attention 如何降低复杂度？"
        ),
    },
    {
        "id": "attn_002",
        "topic": "Multi-Head Attention 设计动机",
        "content": (
            "多头注意力：MultiHead(Q,K,V) = Concat(head_1,...,head_h)·W^O\n"
            "每个 head_i = Attention(Q·W_i^Q, K·W_i^K, V·W_i^V)\n"
            "设计动机：单头 Attention 只能在一个表示子空间捕捉依赖，多头允许模型从不同角度（语法、语义、共指等）同时关注不同位置。\n"
            "d_model=512, h=8 时每头 d_k=64，总计算量和单头 d=512 相同，但表达能力更强。\n"
            "MHA → MQA → GQA 的演变：减少 KV 头数以压缩 KV Cache 显存，接受少量精度损失换推理效率。\n"
            "GQA（Grouped Query Attention）：将 Q 头分组，每组共享一对 KV，LLaMA-2/3 采用此设计。"
        ),
    },
    # ────────── KV Cache ──────────
    {
        "id": "kvcache_001",
        "topic": "KV Cache 原理与显存计算",
        "content": (
            "KV Cache 机制：在自回归解码阶段，每次生成新 token 时，历史 token 的 K/V 不需要重新计算，缓存可复用。\n"
            "两个阶段：\n"
            "  - Prefill（预填充）：一次性处理整个 prompt，计算所有 token 的 K/V 并缓存，是计算密集型（compute-bound）\n"
            "  - Decode（解码）：每步生成 1 个 token，从缓存读取历史 K/V，是带宽密集型（memory-bound）\n"
            "KV Cache 显存公式：M_kv = 2 × L × H × d_h × n × bytes\n"
            "  - 2 = K 和 V 两个矩阵\n"
            "  - L = 层数，H = 注意力头数，d_h = 每头维度，n = 序列长度，bytes = 精度字节数\n"
            "示例（LLaMA-7B, BF16）：L=32, H=32, d_h=128, n=4096, bytes=2\n"
            "  M_kv = 2×32×32×128×4096×2 = 2 GB\n"
            "优化技术：GQA/MQA 减少头数，PagedAttention（vLLM）解决显存碎片化。"
        ),
    },
    # ────────── RLHF / PPO ──────────
    {
        "id": "rlhf_001",
        "topic": "RLHF 三阶段与 PPO",
        "content": (
            "RLHF 三个阶段：\n"
            "  1. SFT：在人工标注数据上监督微调，注入基础对话能力\n"
            "  2. Reward Model 训练：用偏好数据训练 RM，学会对回复质量打分\n"
            "  3. PPO 强化学习：用 RM 分数作为 reward 优化 Policy\n"
            "PPO 目标函数：L_CLIP(θ) = E[min(r_t(θ)·A_t, clip(r_t(θ), 1-ε, 1+ε)·A_t)]\n"
            "  r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)（importance sampling ratio）\n"
            "  clip 防止策略更新过大，ε 通常为 0.2\n"
            "RLHF 中同时运行 4 个模型：Policy（梯度），Ref（冻结），Reward（冻结），Value（梯度）\n"
            "KL 惩罚项：r_total = r_RM - β·KL[π_θ||π_ref]，防止 Policy 偏离 SFT 点太远（reward hacking）\n"
            "工程挑战：4 模型同时运行，显存压力巨大；PPO 训练极度不稳定，超参数敏感。"
        ),
    },
    # ────────── DPO ──────────
    {
        "id": "dpo_001",
        "topic": "DPO 直接偏好优化原理推导",
        "content": (
            "DPO 核心洞见：RLHF 的最优策略有闭合解，可以直接用偏好数据优化，无需显式 RM。\n"
            "推导过程：\n"
            "  1. RLHF 目标：max_π E[r(x,y)] - β·KL[π(·|x)||π_ref(·|x)]\n"
            "  2. 最优解（变分推导）：π*(y|x) = π_ref(y|x)·exp(r(x,y)/β) / Z(x)\n"
            "     其中 Z(x) = Σ_y π_ref(y|x)·exp(r(x,y)/β) 是归一化常数\n"
            "  3. 反解隐式奖励：r*(x,y) = β·log[π*(y|x)/π_ref(y|x)] + β·log Z(x)\n"
            "  4. 代入 Bradley-Terry 偏好模型，Z(x) 在 y_w 和 y_l 之间消去：\n"
            "     P(y_w ≻ y_l|x) = σ(r*(x,y_w) - r*(x,y_l))\n"
            "  5. DPO Loss = -E[log σ(β·(log[π_θ(y_w|x)/π_ref(y_w|x)] - log[π_θ(y_l|x)/π_ref(y_l|x)]))]\n"
            "DPO 隐式奖励：r_implicit(x,y) = β·log[π_θ(y|x)/π_ref(y|x)]\n"
            "失效场景：当 chosen/rejected 回复相似度极高时，log ratio 差值接近 0，梯度信号弱；数据质量比 RLHF 更关键。"
        ),
    },
    # ────────── LoRA ──────────
    {
        "id": "lora_001",
        "topic": "LoRA 低秩适配原理",
        "content": (
            "LoRA 核心：预训练权重 W₀ 冻结，仅更新低秩增量 ΔW = B·A，其中 B∈R^{d×r}, A∈R^{r×k}, r≪min(d,k)\n"
            "前向传播：h = W₀x + (α/r)·BAx，其中 α/r 是 scaling factor\n"
            "初始化：A 用随机高斯，B 用全零 → 训练开始时 ΔW=0，即从原模型无扰动开始训练\n"
            "  为什么 B=0 而不是 A=0？如果 A=0 则梯度∂L/∂A=0（因为 B·0=0，梯度死亡）\n"
            "Scaling factor α/r：等价于学习率缩放，增大 r 时适当增大 α 保持更新幅度稳定\n"
            "低秩假设的依据：Intrinsic Dimensionality 研究表明，预训练模型在微调时的有效参数维度远低于全量参数维度（几十到几百维）\n"
            "应用位置：原论文加在 Q/V，实践中通常加在所有 Linear（包括 FFN），精度更好\n"
            "参数量对比：7B 全量微调 ~14GB，LoRA r=8 加在 Q/K/V/O ~50MB"
        ),
    },
    # ────────── Flash Attention ──────────
    {
        "id": "flash_attn_001",
        "topic": "Flash Attention IO-Aware 算法",
        "content": (
            "问题根源：标准 Attention 的瓶颈不在 FLOPs，而在 HBM（高带宽显存）的 IO 次数。\n"
            "  标准 Attention HBM IO：O(n²) — 需要将完整 n×n attention 矩阵写入和读出 HBM\n"
            "  Flash Attention HBM IO：O(n²d/M) — M 是 SRAM 大小，IO 大幅减少\n"
            "核心技术：Tiling + Online Softmax\n"
            "  Tiling：将 Q/K/V 分块加载到 SRAM（4MB），在 SRAM 内完成 QKᵀ 计算，避免中间结果写回 HBM\n"
            "  Online Softmax：逐块更新 softmax 统计量，无需存储完整 attention 矩阵\n"
            "  Online Softmax 更新：维护 m（当前最大值）和 l（归一化因子），处理新块时：\n"
            "    m_new = max(m_old, max(new_block))\n"
            "    l_new = exp(m_old - m_new)·l_old + Σ exp(x - m_new)\n"
            "Flash Attention 2 改进：\n"
            "  - 减少非矩阵乘法 FLOPs（softmax 部分）\n"
            "  - 改进并行化策略（sequence 维度并行），提升 GPU SM 利用率\n"
            "  - causal mask 只计算下三角，减少一半计算量"
        ),
    },
    # ────────── 量化 ──────────
    {
        "id": "quant_001",
        "topic": "LLM 量化技术全景",
        "content": (
            "量化基础：将 FP16/BF16 权重映射到低精度整数，减少显存和提升推理速度。\n"
            "权重量化 vs 激活量化：激活量化精度损失更大，因为激活值分布动态变化且存在异常值。\n"
            "LLM.int8()（bitsandbytes）：\n"
            "  - 问题：LLM 激活中 ~0.1% 的特征维度存在极端异常值（outlier features，幅值比其他维度大 100x）\n"
            "  - 解法：混合精度分解，将 outlier 维度保留在 FP16，其余维度量化为 INT8\n"
            "  - 代价：额外的分解/合并开销，实际推理加速不如理论值\n"
            "GPTQ（Post-Training Quantization）：\n"
            "  - 基于二阶优化（Hessian），逐层最小化量化误差\n"
            "  - 支持 INT4，精度损失比朴素量化小很多\n"
            "AWQ（Activation-aware Weight Quantization）：\n"
            "  - 发现：并非所有权重同等重要，重要权重（对应激活 outlier 通道）需要保护\n"
            "  - 通过 per-channel scaling 保护重要权重，无需重构 Hessian，更高效\n"
            "精度-显存权衡：FP16(2B/param) > INT8(1B) > INT4(0.5B)，精度递减但显存递减"
        ),
    },
    # ────────── 位置编码 ──────────
    {
        "id": "pos_enc_001",
        "topic": "RoPE 旋转位置编码",
        "content": (
            "RoPE 核心公式：对位置 m 的向量 q，应用旋转矩阵 R_Θ,m：\n"
            "  RoPE(q, m) = R_Θ,m · q，其中旋转角 θ_i = m · base^(-2i/d)\n"
            "相对位置特性（关键数学性质）：\n"
            "  ⟨R_Θ,m·q, R_Θ,n·k⟩ = q^T · R_Θ,n-m^T · k\n"
            "  内积只依赖相对位置 (n-m)，具有平移不变性\n"
            "实现：将向量拆分为 2D 对，每对旋转角度不同（低维旋转快，高维旋转慢）\n"
            "长度外推问题：直接外推时，超出训练长度的相对位置对应的旋转角度未见过，注意力分数下降\n"
            "外推方案：\n"
            "  - Position Interpolation：线性压缩位置索引，使其落在训练范围内\n"
            "  - YaRN：非均匀插值，高频维度插值，低频维度外推\n"
            "  - LongRoPE：动态调整不同频率的缩放因子\n"
            "ALiBi 对比：不修改位置编码，直接在 attention score 上加线性偏置 -|i-j|·m，"
            "外推能力更强但绝对位置信息表达弱于 RoPE。"
        ),
    },
    # ────────── Scaling Law ──────────
    {
        "id": "scaling_001",
        "topic": "Chinchilla Scaling Law",
        "content": (
            "Kaplan et al. 2020 结论：固定计算量，优先扩大模型参数（数据次之），导致 GPT-3 等模型训练 token 数不足。\n"
            "Chinchilla（Hoffmann et al. 2022）核心发现：\n"
            "  最优计算分配：N ∝ C^0.5，D ∝ C^0.5，即参数量和 token 数应等比增长\n"
            "  Chinchilla 公式：最优 N 和 D 满足 N_opt ≈ 0.75·sqrt(C·FLOPs_per_token)\n"
            "  经验规则：每个参数约需 20 tokens 训练（Chinchilla ratio）\n"
            "GPT-3 验证：175B 参数用 300B tokens 训练，按 Chinchilla 应用约 3.5T tokens\n"
            "对现代 LLM 的影响：\n"
            "  - LLaMA 系列：用更少参数 + 更多 token（LLaMA-2 7B 用 2T tokens）\n"
            "  - 推理效率优先：小参数+长训练 > 大参数+短训练（inference cost 更低）\n"
            "局限性：Chinchilla 研究的是最大化单次训练效果，没有考虑推理成本"
        ),
    },
    # ────────── MoE ──────────
    {
        "id": "moe_001",
        "topic": "Sparse MoE 混合专家架构",
        "content": (
            "MoE 结构：将 FFN 替换为 N 个 Expert FFN + Router，每次只激活 Top-K 个 Expert\n"
            "Router 公式：scores = softmax(W_r · x)，选 Top-K scores 对应的 Expert\n"
            "参数量 vs 计算量：MoE 参数量 = Dense 的 N 倍，但 FLOP 只是 Dense 的 K/N 倍\n"
            "Expert Collapse（专家坍塌）：\n"
            "  成因：Router 初始随机，某个 Expert 偶然被选中频率略高 → 更新更多 → 能力更强 → 被选中更多（正反馈死循环）\n"
            "  结果：大部分 Expert 几乎不被使用，模型退化为 Dense\n"
            "Switch Transformer Auxiliary Loss：\n"
            "  L_aux = α · N · Σ_i f_i · P_i\n"
            "  f_i = 实际路由到 Expert_i 的 token 比例，P_i = Router 给 Expert_i 的平均概率\n"
            "  惩罚分布不均匀性，鼓励负载均衡\n"
            "DeepSeek-V2/V3 改进：\n"
            "  - Shared Expert：始终激活的公共专家，处理所有 token 的共性特征\n"
            "  - Routed Expert：通过 Router 选择的专门专家，处理特定领域知识\n"
            "  - 细粒度专家划分：更多更小的 Expert，更精细的知识分工"
        ),
    },
    # ────────── Speculative Decoding ──────────
    {
        "id": "spec_dec_001",
        "topic": "Speculative Decoding 推测解码",
        "content": (
            "算法流程：\n"
            "  1. Draft Model 连续生成 γ 个草稿 token：x̃_1, ..., x̃_γ\n"
            "  2. Target Model 一次性对 γ+1 个位置并行前向传播（高效！）\n"
            "  3. 逐个验证草稿 token，使用修正拒绝采样保证分布正确\n"
            "验证机制（关键！非简单接受/拒绝）：\n"
            "  接受概率：α_i = min(1, p_target(x̃_i) / p_draft(x̃_i))\n"
            "  若拒绝：从校正分布 (p_target - p_draft)_+ 中采样新 token\n"
            "  这保证了最终输出分布和直接用 Target Model 采样完全等价（不损失质量）\n"
            "期望加速比推导：\n"
            "  每次 draft + verify 耗时 ≈ 1 次 Target forward（因为 Target 并行处理 γ 个位置）\n"
            "  期望接受 token 数 = Σ_{i=0}^{γ} α^i = (1-α^{γ+1})/(1-α)\n"
            "  理论加速比上界（α=1 时）= γ+1\n"
            "适用场景：Target Model 大（推理慢）+ Draft Model 与 Target 分布相近"
        ),
    },
    # ────────── 训练稳定性 ──────────
    {
        "id": "train_001",
        "topic": "LLM 训练稳定性与显存估算",
        "content": (
            "训练时显存组成（以 7B FP32 为例）：\n"
            "  - 模型权重：7B × 4 bytes = 28 GB\n"
            "  - 梯度：等于权重大小 = 28 GB\n"
            "  - AdamW optimizer states：一阶矩 + 二阶矩，各 = 权重大小 = 28+28 = 56 GB\n"
            "  - 总计（不含激活）：28+28+56 = 112 GB\n"
            "  - 混合精度（BF16 权重 + FP32 optimizer states）：\n"
            "    - BF16 权重/梯度：7B×2×2 = 28 GB\n"
            "    - FP32 optimizer states：7B×4×2 = 56 GB，总 84 GB\n"
            "激活值估算（seq_len=2048, batch=1, layers=32）：\n"
            "  每层激活 ≈ batch × seq × d_model × 2 bytes ≈ 1×2048×4096×2 ≈ 16 MB\n"
            "  32 层 × 各中间激活（约 10-15x 倍数）≈ 5-8 GB\n"
            "Gradient Checkpointing：\n"
            "  - 不开启：需保存所有层激活用于反向传播\n"
            "  - 开启后：只保存层间边界激活，反向传播时重新计算层内激活\n"
            "  - 额外计算：约增加 33% 的前向计算量（重计算一次）\n"
            "  - 节省：激活值显存降低约 √L 倍（L=层数）"
        ),
    },
    # ────────── vLLM PagedAttention ──────────
    {
        "id": "vllm_001",
        "topic": "vLLM PagedAttention 推理优化",
        "content": (
            "传统 KV Cache 问题：为每个 request 预留最大序列长度的连续显存，导致严重内部碎片化。\n"
            "PagedAttention 设计：\n"
            "  借鉴 OS 虚拟内存分页机制：\n"
            "  - KV Cache 按 block（页面，通常 16 tokens）分配，非连续物理块\n"
            "  - 维护逻辑块 → 物理块的页表映射\n"
            "  - 不同 request 的 KV blocks 可穿插存储，消除内部碎片\n"
            "  - Prefix sharing：多个 request 共享 system prompt 的 KV blocks（COW 机制）\n"
            "Continuous Batching（连续批处理）：\n"
            "  传统 Static Batching：同一 batch 内所有 request 必须完成，等最长序列结束才换批\n"
            "  Continuous Batching：某个 request 完成后立即插入新 request，GPU 始终满负荷\n"
            "  优势：GPU 利用率从 ~30% 提升至 ~80%+，吞吐量提升 2-4x\n"
            "  实现：iteration-level scheduling，每个 forward step 后重新调度 batch 构成"
        ),
    },
    # ────────── RAG 检索增强 ──────────
    {
        "id": "rag_001",
        "topic": "RAG 检索增强生成技术栈",
        "content": (
            "RAG 失效模式（面试常考）：\n"
            "  1. 检索失效：query 和 document 语义不匹配，检索到不相关内容 → 模型被误导\n"
            "  2. Lost-in-the-middle：关键信息在长上下文中间时，模型倾向忽略，注意力偏向首尾\n"
            "  3. 知识冲突：检索到的文档与模型参数知识矛盾，模型难以判断哪个权威\n"
            "Dense vs Sparse Retrieval：\n"
            "  BM25（稀疏）：基于词频，精确词匹配时优于 Dense，低资源场景可靠\n"
            "  Dense（DPR/E5 等）：语义相似，同义词/释义匹配优势，但需要领域 fine-tune\n"
            "  Hybrid：结合两者，用 RRF（Reciprocal Rank Fusion）融合排名\n"
            "高级 RAG：\n"
            "  HyDE：先让 LLM 生成假设答案，再用假设答案检索（解决 query-doc 分布差异）\n"
            "  RAG-Fusion：生成多个变体 query 分别检索，结果融合\n"
            "  Interleaved RAG（如 Self-RAG）：生成过程中动态决定是否检索，细粒度按需检索"
        ),
    },
    # ────────── LayerNorm ──────────
    {
        "id": "norm_001",
        "topic": "LayerNorm vs BatchNorm，Pre-LN vs Post-LN",
        "content": (
            "归一化公式对比：\n"
            "  BatchNorm：在 batch 维度归一化，统计 (B, H, W) 维的均值/方差，保留 C 维\n"
            "  LayerNorm：在特征维度归一化，对单个样本的 (d_model,) 维度求均值/方差\n"
            "  公式：LN(x) = (x - μ) / (σ + ε) × γ + β，其中 μ, σ 在 d_model 维度计算\n"
            "LN 适合 Transformer 的原因：\n"
            "  - 变长序列：BN 需要固定 batch 内所有样本等长，LN 对每个位置独立归一化\n"
            "  - 小 batch：BN 在 batch_size=1 时统计量噪声极大，LN 不依赖 batch size\n"
            "Post-LN（原始 Transformer）vs Pre-LN（现代 LLM 标配）：\n"
            "  Post-LN：残差后归一化，梯度需要穿过 LN，深层网络梯度消失严重\n"
            "  Pre-LN：残差前归一化（LN → 子层 → 残差），梯度路径更短更稳定\n"
            "  GPT-2 切换到 Pre-LN 的原因：Post-LN 在深层网络训练不稳定，需要精细的 warmup"
        ),
    },
]


def build_knowledge_base(
    kb_path: str = "./rag_db",
    collection_name: str = "llm_knowledge",
    embed_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    device: str = "cpu",  # CPU 推理，节省 GPU 显存给主模型
) -> None:
    """
    构建 ChromaDB 向量知识库。

    设计考虑：
    - Embedding 模型运行在 CPU，避免和主推理模型争 GPU 显存
    - 使用 PersistentClient 持久化到磁盘，只需构建一次
    - Collection 已存在时先删除再重建，确保内容最新
    """
    embed_model = _resolve_embed_model(embed_model)

    print(f"正在构建知识库，Embedding 模型: {embed_model}（{device}）")
    print(f"知识库路径: {kb_path}")

    # 初始化 ChromaDB 持久化客户端
    client = chromadb.PersistentClient(path=kb_path)

    # 配置 Sentence Transformers Embedding 函数
    try:
        embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=embed_model,
            device=device,
        )
    except Exception as e:
        raise RuntimeError(
            "Embedding 模型初始化失败。\n"
            f"当前模型: {embed_model}\n"
            f"错误信息: {e}\n\n"
            "可选解决方案：\n"
            "1) 使用 HuggingFace 镜像后重试：\n"
            "   export HF_ENDPOINT=https://hf-mirror.com\n"
            "   python rag/build_kb.py\n\n"
            "2) 先下载到本地再指定路径：\n"
            "   modelscope download --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2\n"
            "   python rag/build_kb.py --embed-model ~/.cache/modelscope/hub/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2\n"
        ) from e

    # 如果 Collection 已存在则删除（重建保证内容最新）
    try:
        client.delete_collection(name=collection_name)
        print(f"已删除旧的 Collection: {collection_name}")
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
    )

    # 批量添加文档
    docs = [item["content"] for item in KNOWLEDGE_BASE]
    ids  = [item["id"]      for item in KNOWLEDGE_BASE]
    metas = [{"topic": item["topic"]} for item in KNOWLEDGE_BASE]

    collection.add(
        documents=docs,
        ids=ids,
        metadatas=metas,
    )

    print(f"✓ 知识库构建完成，共写入 {len(KNOWLEDGE_BASE)} 条知识条目")
    print("条目列表：")
    for item in KNOWLEDGE_BASE:
        print(f"  [{item['id']}] {item['topic']}")


def _resolve_embed_model(embed_model: str) -> str:
    """
    优先使用本地缓存模型，避免网络超时。

    支持三种输入：
    1) HuggingFace 模型名：paraphrase-multilingual-MiniLM-L12-v2
    2) sentence-transformers 全名：sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    3) 本地目录路径
    """
    # 1) 直接传了本地路径
    expanded = os.path.expanduser(embed_model)
    if os.path.isdir(expanded):
        return expanded

    # 2) 自动查找本地缓存（ModelScope + HuggingFace）
    candidates = []

    # ModelScope 常见缓存路径
    candidates.append(
        os.path.expanduser(
            "~/.cache/modelscope/hub/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
    )

    # HuggingFace snapshots 缓存路径
    hf_pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/*"
    )
    candidates.extend(glob.glob(hf_pattern))

    # sentence-transformers 前缀形式
    if embed_model.startswith("sentence-transformers/"):
        bare_name = embed_model.split("/", 1)[1]
    else:
        bare_name = embed_model

    if bare_name == "paraphrase-multilingual-MiniLM-L12-v2":
        for path in candidates:
            if os.path.isdir(path):
                print(f"检测到本地 embedding 缓存，自动使用: {path}")
                return path

    # 3) 回退到原始模型名（在线下载）
    return embed_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 ChromaDB LLM 知识库")
    parser.add_argument("--kb-path", default="./rag_db", help="知识库持久化目录")
    parser.add_argument("--collection-name", default="llm_knowledge", help="Collection 名称")
    parser.add_argument(
        "--embed-model",
        default="paraphrase-multilingual-MiniLM-L12-v2",
        help="Embedding 模型名或本地路径",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Embedding 推理设备")
    args = parser.parse_args()

    build_knowledge_base(
        kb_path=args.kb_path,
        collection_name=args.collection_name,
        embed_model=args.embed_model,
        device=args.device,
    )
