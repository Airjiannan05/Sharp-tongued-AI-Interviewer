#!/usr/bin/env bash
# ============================================================
# AI 毒舌面试官 · 一键环境安装脚本
# 方案：conda 建环境 + uv 安装包（最快）
# 用法：bash setup_env.sh
# ============================================================
set -e

ENV_NAME="interviewer"
PYTHON_VER="3.10"

echo "================================================"
echo " Step 1: 检测工具链"
echo "================================================"

# 检测 conda
if ! command -v conda &>/dev/null; then
    echo "✗ 未找到 conda，请先安装 Miniconda："
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  bash Miniconda3-latest-Linux-x86_64.sh"
    exit 1
fi
echo "✓ conda: $(conda --version)"

# 检测 ROCm
if command -v rocminfo &>/dev/null; then
    ROCM_VER=$(rocminfo 2>/dev/null | grep -m1 "ROCm" | awk '{print $NF}' || echo "已安装")
    echo "✓ ROCm: $ROCM_VER"
    USE_ROCM=true
else
    echo "⚠ 未检测到 ROCm，将安装 CPU 版 PyTorch（AMD 显卡请确认 ROCm 已安装）"
    USE_ROCM=false
fi

echo ""
echo "================================================"
echo " Step 2: 创建 conda 环境 [$ENV_NAME / Python $PYTHON_VER]"
echo "================================================"

# 若环境已存在则跳过创建
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠ 环境 '$ENV_NAME' 已存在，跳过创建（如需重建：conda env remove -n $ENV_NAME）"
else
    conda create -y -n "$ENV_NAME" python="$PYTHON_VER"
    echo "✓ conda 环境创建完成"
fi

# 激活环境（source 方式兼容非交互式 shell）
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
echo "✓ 已激活环境: $CONDA_PREFIX"

echo ""
echo "================================================"
echo " Step 3: 安装 uv（极速 pip 替代品）"
echo "================================================"

if ! command -v uv &>/dev/null; then
    pip install -q uv
    echo "✓ uv 安装完成"
else
    echo "✓ uv 已存在: $(uv --version)"
fi

echo ""
echo "================================================"
echo " Step 4: 安装 PyTorch（ROCm / CPU）"
echo "================================================"

if $USE_ROCM; then
    # 检测 ROCm 版本决定安装哪个 wheel
    ROCM_SHORT=$(rocminfo 2>/dev/null | grep -oP 'ROCm \K[0-9]+\.[0-9]+' | head -1 || echo "6.2")
    echo "检测到 ROCm $ROCM_SHORT，使用对应 wheel..."

    case "$ROCM_SHORT" in
        6.3*) ROCM_TAG="rocm6.3" ;;
        6.2*) ROCM_TAG="rocm6.2" ;;
        6.1*) ROCM_TAG="rocm6.1" ;;
        6.0*) ROCM_TAG="rocm6.0" ;;
        *)    ROCM_TAG="rocm6.2" ;;  # 默认用 6.2
    esac

    uv pip install torch torchvision torchaudio \
        --index-url "https://download.pytorch.org/whl/${ROCM_TAG}"
    echo "✓ PyTorch ROCm ($ROCM_TAG) 安装完成"
else
    uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    echo "✓ PyTorch CPU 安装完成"
fi

echo ""
echo "================================================"
echo " Step 5: 安装项目依赖（uv 并发加速）"
echo "================================================"

# 用 uv 安装其余依赖（自动并发下载，比 pip 快 3-10x）
uv pip install \
    "transformers>=4.45.0" \
    "sentencepiece>=0.1.99" \
    "tiktoken>=0.7.0" \
    "numpy>=1.24.0" \
    "tqdm>=4.66.0" \
    "pymupdf>=1.24.0" \
    "faster-whisper>=1.0.0" \
    "edge-tts>=6.1.12" \
    "nest-asyncio>=1.6.0" \
    "chromadb>=0.5.0" \
    "sentence-transformers>=3.0.0" \
    "gradio>=4.40.0"

echo "✓ 所有依赖安装完成"

echo ""
echo "================================================"
echo " Step 6: 验证关键模块"
echo "================================================"

python - <<'PYCHECK'
import sys
ok = True

checks = [
    ("torch",                   "PyTorch"),
    ("transformers",            "Transformers"),
    ("fitz",                    "PyMuPDF"),
    ("faster_whisper",          "Faster-Whisper"),
    ("edge_tts",                "Edge-TTS"),
    ("chromadb",                "ChromaDB"),
    ("sentence_transformers",   "SentenceTransformers"),
    ("gradio",                  "Gradio"),
    ("nest_asyncio",            "nest-asyncio"),
]

for mod, name in checks:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "?")
        print(f"  ✓ {name:<22} {ver}")
    except ImportError as e:
        print(f"  ✗ {name:<22} 导入失败: {e}")
        ok = False

# 额外检测 GPU
try:
    import torch
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n  ✓ GPU: {gpu} ({vram:.1f} GB VRAM)")
        print(f"  ✓ CUDA/ROCm 可用")
    else:
        print("\n  ⚠ torch.cuda.is_available() = False（仅 CPU 模式）")
except Exception as e:
    print(f"  ✗ GPU 检测失败: {e}")

sys.exit(0 if ok else 1)
PYCHECK

echo ""
echo "================================================"
echo " ✅ 环境配置完成！"
echo "================================================"
echo ""
echo "后续使用方式："
echo "  conda activate $ENV_NAME"
echo ""
echo "训练流程："
echo "  python data/generate_interviewer_data.py   # 生成训练数据"
echo "  python sft_train.py                        # SFT 微调"
echo "  python dpo_train.py                        # DPO 对齐"
echo "  python rag/build_kb.py                     # 构建知识库"
echo "  python app.py                              # 启动 Web UI"
echo ""
