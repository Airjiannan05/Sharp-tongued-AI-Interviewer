"""
=============================================================
多模态感知层 ── 语音输入/输出模块
=============================================================
STT (Speech-to-Text)：Faster-Whisper（开源，支持 GPU/CPU）
TTS (Text-to-Speech)：Edge-TTS（Microsoft Edge 神经网络 TTS，免费）

设计选择：
  • Faster-Whisper > OpenAI Whisper：
    CTranslate2 后端，推理速度约快 4x，显存更低
  • Edge-TTS 声音选择：
    - zh-CN-YunxiNeural  → 青年男声，清晰冷静（默认，适合冷酷面试官）
    - zh-CN-YunjianNeural → 成年男声，更具压迫感
    - zh-CN-XiaoxiaoNeural → 女声，温柔但清晰

AMD ROCm 兼容性：
  Faster-Whisper 的 CTranslate2 在 ROCm 下需要 compute_type="float32" 或 "int8"
  （ROCm 不支持 float16 CTranslate2，如遇问题请改为 device="cpu"）
=============================================================
"""

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
#   STT：Faster-Whisper
# ════════════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def _get_whisper_model(model_size: str = "medium", device: str = "cpu"):
    """
    单例模式加载 Faster-Whisper 模型（避免重复初始化）。

    使用 @lru_cache 实现懒加载单例：
    - 第一次调用时加载模型（耗时约 5-10s）
    - 后续调用直接返回缓存的模型实例

    device 选择说明：
      - "cuda" (ROCm): 速度快，但 compute_type 需要用 "float32"（ROCm 限制）
      - "cpu":        速度慢但稳定，适合 Whisper 这种轻量任务
    """
    try:
        from faster_whisper import WhisperModel

        # ROCm 上 CTranslate2 的 compute_type 需特别注意
        # float16 在部分 ROCm 版本下会报错，推荐 int8 或 float32
        compute_type = "int8" if device == "cpu" else "float32"

        logger.info(f"加载 Faster-Whisper 模型: {model_size} ({device}, {compute_type})")
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=4,       # CPU 模式下的线程数
            num_workers=1,
        )
        logger.info("✓ Faster-Whisper 加载成功")
        return model

    except ImportError:
        logger.error("faster-whisper 未安装，请运行: pip install faster-whisper")
        return None
    except Exception as e:
        logger.error(f"Whisper 模型加载失败: {e}")
        return None


def transcribe_audio(
    audio_path: str,
    model_size: str = "medium",
    device: str = "cpu",      # 默认 CPU，节省 GPU 显存
    language: str = "zh",     # 中文优先
) -> str:
    """
    将音频文件转录为文字。

    参数
    ────
    audio_path : 音频文件路径（WAV / MP3 / M4A 等格式均可）
    model_size : Whisper 模型大小（tiny/base/small/medium/large-v3）
    device     : 推理设备
    language   : 目标语言，"zh"=中文，None=自动检测

    返回
    ────
    转录的文字字符串
    """
    if not audio_path or not os.path.exists(audio_path):
        return ""

    model = _get_whisper_model(model_size, device)
    if model is None:
        logger.warning("Whisper 不可用，跳过语音转文字")
        return ""

    try:
        # transcribe 返回 (segments_generator, info)
        # segments 是懒加载的生成器，需要迭代完才能得到全部结果
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            language=language,
            vad_filter=True,      # 启用静音检测，去除无声片段
            vad_parameters={
                "min_silence_duration_ms": 500,  # 500ms 静音视为结束
            },
        )

        # 拼接所有 segment 的文本
        transcript = "".join(seg.text for seg in segments).strip()
        logger.info(
            f"语音转文字完成: {len(transcript)} 字符 "
            f"(检测语言: {info.language}, 置信度: {info.language_probability:.2f})"
        )
        return transcript

    except Exception as e:
        logger.error(f"语音转文字失败: {e}")
        return ""


# ════════════════════════════════════════════════════════════
#   TTS：Edge-TTS
# ════════════════════════════════════════════════════════════

# 面试官声音配置
INTERVIEWER_VOICES = {
    "冷酷男声（默认）": "zh-CN-YunxiNeural",
    "压迫男声":         "zh-CN-YunjianNeural",
    "严肃女声":         "zh-CN-XiaochenNeural",
    "标准男声":         "zh-CN-YunyangNeural",
}
DEFAULT_VOICE = "zh-CN-YunxiNeural"
LOCAL_TTS_MODEL_DEFAULT = "./models/tts/zh_CN-huayan-medium.onnx"


def _find_piper_tts_bin() -> Optional[str]:
    """
    查找可用的 Piper TTS 可执行文件。

    注意：Ubuntu `apt install piper` 可能安装的是同名非TTS程序，
    不是 Rhasspy Piper TTS。这里通过 `--help` 输出中是否包含
    `--model` 和 `--output_file` 来判定是否为正确二进制。
    """
    candidates = ["piper", "piper-tts"]
    for name in candidates:
        bin_path = shutil.which(name)
        if not bin_path:
            continue
        try:
            help_out = subprocess.run(
                [bin_path, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            text = (help_out.stdout or "") + "\n" + (help_out.stderr or "")
            if "--model" in text and "--output_file" in text:
                return bin_path
        except Exception:
            continue
    return None


def is_local_tts_ready(local_model_path: str = LOCAL_TTS_MODEL_DEFAULT) -> bool:
    """检查本地 Piper TTS 是否可用（正确的 piper 二进制 + onnx 模型）。"""
    model_ok = os.path.isfile(os.path.expanduser(local_model_path))
    piper_ok = _find_piper_tts_bin() is not None
    return model_ok and piper_ok


async def _synthesize_async(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",    # 语速，"-10%"=慢，"+10%"=快
    volume: str = "+0%",  # 音量
    pitch: str = "-5Hz",  # 音调降低，增加压迫感
) -> bytes:
    """
    异步调用 Edge-TTS 生成音频字节流。

    Edge-TTS 工作原理：
    - 通过 WebSocket 连接微软 Azure TTS 服务（无需 API Key）
    - 流式接收 MP3 音频数据块
    - 完全免费，需要网络连接
    """
    try:
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
        )

        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])

        return b"".join(audio_chunks)

    except ImportError:
        logger.error("edge-tts 未安装，请运行: pip install edge-tts")
        return b""
    except Exception as e:
        logger.error(f"Edge-TTS 合成失败: {e}")
        return b""


def synthesize_speech(
    text: str,
    voice: str = DEFAULT_VOICE,
    output_path: Optional[str] = None,
    engine: str = "edge",
    local_model_path: str = LOCAL_TTS_MODEL_DEFAULT,
) -> Optional[str]:
    """
    将文本合成为语音，保存为临时 MP3 文件。

    参数
    ────
    text        : 要合成的文字
    voice       : TTS 声音（见 INTERVIEWER_VOICES）
    output_path : 指定输出路径，None=使用临时文件

    返回
    ────
    生成的音频文件路径（str），失败时返回 None

    注意
    ────
    engine      : "edge"（在线）或 "piper"（本地离线）
    local_model_path : Piper 本地 onnx 模型路径

    Edge-TTS 是异步 API，需要在同步上下文中用 asyncio.run() 调用。
    在已有事件循环的环境（如 Jupyter）中，需要用 nest_asyncio。
    """
    if not text.strip():
        return None

    # 截断过长文本（TTS 对超长文本响应慢）
    max_chars = 500
    if len(text) > max_chars:
        # 保留第一句完整话（找到第一个句号/？/！）
        for i, ch in enumerate(text[:max_chars]):
            if ch in "。！？.!?" and i > 50:
                text = text[: i + 1]
                break
        else:
            text = text[:max_chars] + "……"

    # 先走本地离线 Piper（用户可选）
    if engine == "piper":
        local_audio = _synthesize_with_piper(text, output_path, local_model_path)
        if local_audio:
            return local_audio
        logger.warning("本地 Piper TTS 不可用，自动回退到 Edge-TTS")

    try:
        # asyncio.run() 会创建新事件循环，在同步上下文中安全调用
        audio_bytes = asyncio.run(_synthesize_async(text, voice))

        if not audio_bytes:
            return None

        # 写入文件
        if output_path is None:
            # 使用 delete=False 的临时文件，由调用方负责清理
            with tempfile.NamedTemporaryFile(
                suffix=".mp3", delete=False, prefix="interviewer_tts_"
            ) as f:
                f.write(audio_bytes)
                output_path = f.name
        else:
            with open(output_path, "wb") as f:
                f.write(audio_bytes)

        logger.info(f"TTS 合成完成: {len(audio_bytes)} bytes → {output_path}")
        return output_path

    except RuntimeError as e:
        # 可能在已有事件循环的环境中运行（如 Gradio）
        # 使用 nest_asyncio 解决
        if "running event loop" in str(e).lower():
            try:
                import nest_asyncio
                nest_asyncio.apply()
                audio_bytes = asyncio.run(_synthesize_async(text, voice))
                if audio_bytes:
                    with tempfile.NamedTemporaryFile(
                        suffix=".mp3", delete=False, prefix="interviewer_tts_"
                    ) as f:
                        f.write(audio_bytes)
                        return f.name
            except ImportError:
                logger.warning(
                    "在事件循环中运行 TTS 需要 nest_asyncio: pip install nest_asyncio"
                )
        logger.error(f"TTS 失败: {e}")
        return None
    except Exception as e:
        logger.error(f"TTS 失败: {e}")
        return None


def _synthesize_with_piper(
    text: str,
    output_path: Optional[str],
    local_model_path: str,
) -> Optional[str]:
    """
    使用 Piper 本地模型离线合成语音（WAV）。

    依赖：
      1) 正确的 Piper TTS 可执行文件在 PATH 中
      2) 本地 onnx 模型存在
    """
    piper_bin = _find_piper_tts_bin()
    model_path = os.path.expanduser(local_model_path)

    if piper_bin is None:
        logger.warning(
            "未找到可用的 Piper TTS 二进制。\n"
            "提示：`apt install piper` 常常安装的是同名非TTS程序。\n"
            "请安装 Rhasspy Piper（或 piper-tts）后重试。"
        )
        return None
    if not os.path.isfile(model_path):
        logger.warning(f"本地 TTS 模型不存在: {model_path}")
        return None

    # Piper 输出 wav，更适合本地离线场景
    if output_path is None:
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False, prefix="interviewer_tts_local_"
        ) as f:
            output_path = f.name

    try:
        cmd = [
            piper_bin,
            "--model", model_path,
            "--output_file", output_path,
        ]
        result = subprocess.run(
            cmd,
            input=text,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            logger.error(f"Piper TTS 失败: {result.stderr.strip()}")
            return None

        logger.info(f"本地 Piper TTS 合成完成 → {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"Piper TTS 执行失败: {e}")
        return None


# ══════════════════════════════════════════════════════════
# 快速测试
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    test_text = (
        "你说了解 Transformer，那我问你，Self-Attention 的时间复杂度是多少？"
        "把公式推导一遍，不要只说 O(n²)。"
    )
    print(f"合成文本（{len(test_text)} 字）: {test_text[:50]}...")

    audio_path = synthesize_speech(test_text)
    if audio_path:
        print(f"✓ 音频已生成: {audio_path}")
    else:
        print("✗ 音频合成失败（请检查网络连接和 edge-tts 安装）")
