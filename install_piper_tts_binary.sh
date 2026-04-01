#!/usr/bin/env bash
# 安装 Rhasspy Piper TTS 二进制（Linux x86_64）
# 用法: bash install_piper_tts_binary.sh
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN_DIR="$ROOT_DIR/tools/piper"
mkdir -p "$BIN_DIR"

echo "[1/4] 获取 Piper 最新 release 信息..."

# 尝试多个源获取 release 信息
json_file="/tmp/piper_release_$$.json"
for url in \
  "https://api.github.com/repos/rhasspy/piper/releases/latest" \
  "https://api.ghproxy.com/https://api.github.com/repos/rhasspy/piper/releases/latest"
do
  echo "  尝试: $url"
  if curl -fsSL --max-time 10 "$url" > "$json_file" 2>/dev/null && [ -s "$json_file" ]; then
    if python -c "import json; json.load(open('$json_file'))" 2>/dev/null; then
      echo "  ✓ 成功获取"
      break
    fi
  fi
  echo "  ✗ 失败，尝试下一个源..."
done

if [ ! -s "$json_file" ]; then
  echo "✗ 无法从任何源获取 release 信息"
  echo "  请检查网络连接或手动从以下地址下载:"
  echo "  https://github.com/rhasspy/piper/releases/latest"
  rm -f "$json_file"
  exit 1
fi

asset_url=$(python -c "
import json
with open('$json_file') as f:
    j = json.load(f)
    for a in j.get('assets', []):
        n = a.get('name', '')
        if 'linux' in n.lower() and 'x86_64' in n.lower() and n.endswith('.tar.gz'):
            print(a.get('browser_download_url', ''))
            break
")

if [ -z "$asset_url" ]; then
  echo "✗ 未找到 Linux x86_64 的 Piper 二进制资产"
  echo "  可用资产列表:"
  python -c "import json; [print('  -', a['name']) for a in json.load(open('$json_file')).get('assets',[])]"
  rm -f "$json_file"
  exit 1
fi

rm -f "$json_file"
echo "✓ 发现资产: $asset_url"

echo "[2/4] 下载并解压..."
# 使用国内加速源
archive="$BIN_DIR/piper_linux_x86_64.tar.gz"
download_url="$asset_url"

# 如果是 GitHub 官网链接，尝试使用 ghproxy 加速
if [[ "$asset_url" == *"github.com"* ]]; then
  download_url="https://ghproxy.com/https://github.com${asset_url#*github.com}"
  echo "优先使用加速源: $download_url"
fi

if curl -L --connect-timeout 10 --max-time 3600 -C - -o "$archive" "$download_url" 2>&1 | grep -E "saved|saved to|HTTP|Connection"; then
  echo "✓ 下载完成"
elif [ -s "$archive" ]; then
  echo "⚠ 已下载 $(du -h "$archive" | cut -f1)，继续处理..."
else
  echo "✗ 下载失败，清理并退出"
  rm -f "$archive"
  exit 1
fi

tar -xzf "$archive" -C "$BIN_DIR"

echo "[3/4] 定位可执行文件..."
piper_bin=$(find "$BIN_DIR" -type f -name "piper" | head -1)
if [ -z "$piper_bin" ]; then
  echo "✗ 解压后未找到 piper 可执行文件"
  exit 1
fi
chmod +x "$piper_bin"

echo "[4/4] 写入本项目 PATH 启动提示"
echo "✓ Piper TTS 安装完成: $piper_bin"
echo ""
echo "临时生效："
echo "  export PATH=\"$(dirname "$piper_bin"):\$PATH\""
echo ""
echo "长期生效（任选其一）："
echo "  1) 每次在项目目录执行："
echo "     export PATH=\"$(dirname "$piper_bin"):\$PATH\""
echo "  2) 加入 ~/.bashrc："
echo "     echo 'export PATH=\"$(dirname "$piper_bin"):\$PATH\"' >> ~/.bashrc"
