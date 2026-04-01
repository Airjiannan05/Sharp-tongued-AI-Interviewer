#!/usr/bin/env bash
# 下载并配置本地 Piper TTS（离线可用）
# 用法: bash setup_local_tts.sh
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
TTS_DIR="$ROOT_DIR/models/tts"
MODEL_NAME="zh_CN-huayan-medium"
MODEL_ONNX="$TTS_DIR/${MODEL_NAME}.onnx"
MODEL_JSON="$TTS_DIR/${MODEL_NAME}.onnx.json"

mkdir -p "$TTS_DIR"

echo "[1/3] 检查 Piper TTS 可执行文件..."
PIPER_BIN=""
for c in piper piper-tts; do
  if command -v "$c" >/dev/null 2>&1; then
    if "$c" --help 2>&1 | grep -q -- "--model"; then
      PIPER_BIN="$(command -v "$c")"
      break
    fi
  fi
done

if [ -z "$PIPER_BIN" ]; then
  echo "未检测到可用的 Piper TTS 二进制。"
  echo "注意：你安装的 /usr/bin/piper 可能是同名非TTS程序。"
  echo "请安装 Rhasspy Piper（或 piper-tts）后重试。"
  echo "可参考: https://github.com/rhasspy/piper/releases"
  exit 1
fi
echo "✓ Piper TTS 已就绪: $PIPER_BIN"

# 多源下载（优先镜像，避免 HF 直连超时）
SOURCES=(
  "https://hf-mirror.com/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium"
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium"
)

download_with_fallback() {
  local filename="$1"
  local target="$2"

  if [ -f "$target" ] && [ -s "$target" ]; then
    echo "✓ 已存在: $target"
    return 0
  fi

  for base in "${SOURCES[@]}"; do
    local url="$base/$filename"
    echo "尝试下载: $url"

    # 先用 wget（支持断点续传），再回退到 curl
    if wget -c --tries=2 --waitretry=2 --timeout=12 --read-timeout=20 -O "$target.part" "$url"; then
      mv "$target.part" "$target"
      echo "✓ 下载成功: $target"
      return 0
    fi

    if curl -L --connect-timeout 10 --max-time 1200 -o "$target.part" "$url"; then
      mv "$target.part" "$target"
      echo "✓ 下载成功: $target"
      return 0
    fi

    rm -f "$target.part"
    echo "⚠ 源不可用，切换下一个..."
  done

  echo "✗ 所有下载源均失败: $filename"
  return 1
}

echo "[2/3] 下载中文离线语音模型到 models/tts ..."
download_with_fallback "${MODEL_NAME}.onnx" "$MODEL_ONNX"
download_with_fallback "${MODEL_NAME}.onnx.json" "$MODEL_JSON"

echo "[3/3] 本地 TTS 冒烟测试..."
echo "你好，这是本地离线语音测试。" | "$PIPER_BIN" --model "$MODEL_ONNX" --output_file "$TTS_DIR/test.wav"

echo ""
echo "✓ 完成！"
echo "Piper: $PIPER_BIN"
echo "模型路径: $MODEL_ONNX"
echo "配置路径: $MODEL_JSON"
echo "测试音频: $TTS_DIR/test.wav"
echo ""
echo "在 app.py 中选择: Piper（本地离线）"
