"""
=============================================================
AI 毒舌面试官 ── Gradio 交互界面
=============================================================
入口：python app.py
界面：http://localhost:7860

功能区
──────
① 系统设置面板   : 模型路径、声音选择、TTS 开关
② 简历上传       : PDF 上传 → 自动解析 → 触发开场问题
③ 聊天界面       : 多轮面试对话（文字输入）
④ 语音互动       : 语音回答（Faster-Whisper 转写）+ 面试官语音播报（Edge-TTS）

Pipeline 流程（每次候选人提交回答）
─────────────────────────────────────
  候选人语音/文字 → Faster-Whisper(STT) → AIInterviewer.respond()
  ↑ RAG 知识检索(ChromaDB) + 简历上下文                           ↓
  面试官追问文字 ← Edge-TTS(TTS) ← 追问文字
=============================================================
"""

import logging
import os
import sys
import tempfile
from typing import List, Optional, Tuple

import gradio as gr

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.interviewer import AIInterviewer, GenerationConfig
from pipeline.resume_parser import extract_tech_summary, parse_resume_pdf
from pipeline.speech_io import (
    INTERVIEWER_VOICES,
    DEFAULT_VOICE,
    LOCAL_TTS_MODEL_DEFAULT,
    synthesize_speech,
    transcribe_audio,
)
from rag.retriever import LLMKnowledgeRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
#   全局状态（Gradio 的 State 在函数间传递，这里用单例简化）
# ════════════════════════════════════════════════════════════
_interviewer: Optional[AIInterviewer] = None
_retriever:   Optional[LLMKnowledgeRetriever] = None
_tts_voice:   str = DEFAULT_VOICE
_tts_engine:  str = "edge"
_tts_local_model_path: str = LOCAL_TTS_MODEL_DEFAULT


def _get_interviewer(model_path: str) -> AIInterviewer:
    """获取或重建 AIInterviewer 单例"""
    global _interviewer
    if _interviewer is None or _interviewer._model_path != model_path:
        _interviewer = AIInterviewer(model_path_or_name=model_path)
    return _interviewer


def _get_retriever() -> Optional[LLMKnowledgeRetriever]:
    """获取或初始化 RAG 检索器"""
    global _retriever
    if _retriever is None:
        _retriever = LLMKnowledgeRetriever()
    return _retriever if _retriever.is_available() else None


# ════════════════════════════════════════════════════════════
#   事件处理函数
# ════════════════════════════════════════════════════════════

def on_init_system(model_path: str) -> Tuple[str, str]:
    """
    初始化系统（加载模型 + 初始化 RAG）。
    返回：(状态文本, 日志文本)
    """
    try:
        interviewer = _get_interviewer(model_path)
        interviewer._load_model()   # 提前触发懒加载

        retriever = _get_retriever()
        rag_status = "✓ RAG 知识库已就绪" if retriever else "⚠ RAG 未加载（运行 python rag/build_kb.py）"

        status = f"✅ 系统初始化完成\n模型: {model_path}\n{rag_status}"
        return status, "系统就绪，请上传简历或直接开始面试。"
    except Exception as e:
        return f"❌ 初始化失败: {e}", str(e)


def on_upload_resume(
    resume_file,
    model_path: str,
    voice_name: str,
    enable_tts: bool,
    tts_engine_name: str,
    local_tts_model_path: str,
) -> Tuple[List, Optional[str], str, str]:
    """
    上传简历 → 解析 → 生成开场问题。
    返回：(chat_history, audio_path, resume_info_text, status_text)
    """
    global _tts_voice, _tts_engine, _tts_local_model_path
    _tts_voice = INTERVIEWER_VOICES.get(voice_name, DEFAULT_VOICE)
    _tts_engine = "piper" if tts_engine_name.startswith("Piper") else "edge"
    _tts_local_model_path = local_tts_model_path.strip() or LOCAL_TTS_MODEL_DEFAULT

    try:
        interviewer = _get_interviewer(model_path)
        retriever   = _get_retriever()

        # 解析简历
        if resume_file is not None:
            resume_text = parse_resume_pdf(resume_file.name)
            keywords, summary = extract_tech_summary(resume_text)
            resume_info = (
                f"📄 简历解析完成\n"
                f"• 字符数：{len(resume_text)}\n"
                f"• 技术关键词（{len(keywords)}个）：{', '.join(keywords[:15])}"
            )
        else:
            resume_text = ""
            resume_info = "⚠ 未上传简历，将进行通用 LLM 技术面试"

        # 开始面试，生成开场问题
        interviewer.start_interview(resume_text=resume_text, retriever=retriever)
        opening_question = interviewer.get_opening_question()

        chat_history = [{"role": "assistant", "content": opening_question}]

        # TTS 合成
        audio_path = None
        if enable_tts:
            audio_path = synthesize_speech(
                opening_question,
                voice=_tts_voice,
                engine=_tts_engine,
                local_model_path=_tts_local_model_path,
            )

        return chat_history, audio_path, resume_info, "✅ 面试已开始"

    except Exception as e:
        logger.exception("启动面试失败")
        error_msg = f"❌ 启动面试失败: {e}"
        return (
            [{"role": "assistant", "content": error_msg}],
            None,
            "",
            error_msg,
        )


def on_text_submit(
    user_message: str,
    chat_history: List,
    model_path: str,
    enable_tts: bool,
    tts_engine_name: str,
    local_tts_model_path: str,
) -> Tuple[List, Optional[str], str]:
    """
    候选人提交文字回答 → 生成追问。
    返回：(chat_history, audio_path, 清空后的输入框)
    """
    if not user_message.strip():
        return chat_history, None, ""

    interviewer = _get_interviewer(model_path)

    # 添加用户消息到 UI
    chat_history = chat_history + [{"role": "user", "content": user_message}]

    try:
        response = interviewer.respond(user_message)
    except Exception as e:
        logger.exception("生成回复失败")
        response = f"（系统错误: {e}）"

    chat_history = chat_history + [{"role": "assistant", "content": response}]

    tts_engine = "piper" if tts_engine_name.startswith("Piper") else "edge"
    tts_model_path = local_tts_model_path.strip() or LOCAL_TTS_MODEL_DEFAULT

    # TTS
    audio_path = None
    if enable_tts:
        audio_path = synthesize_speech(
            response,
            voice=_tts_voice,
            engine=tts_engine,
            local_model_path=tts_model_path,
        )

    return chat_history, audio_path, ""


def on_voice_submit(
    audio_path: Optional[str],
    chat_history: List,
    model_path: str,
    enable_tts: bool,
    tts_engine_name: str,
    local_tts_model_path: str,
) -> Tuple[List, Optional[str]]:
    """
    候选人提交语音回答 → Faster-Whisper 转文字 → 生成追问。
    返回：(chat_history, audio_path)
    """
    if audio_path is None:
        return chat_history, None

    # STT
    transcript = transcribe_audio(audio_path)
    if not transcript.strip():
        chat_history = chat_history + [{
            "role": "user",
            "content": "（语音内容为空或识别失败）"
        }]
        return chat_history, None

    new_history, audio_out, _ = on_text_submit(
        transcript,
        chat_history,
        model_path,
        enable_tts,
        tts_engine_name,
        local_tts_model_path,
    )
    # 将识别到的文字标注到用户消息中
    for msg in reversed(new_history):
        if msg["role"] == "user" and msg["content"] == transcript:
            msg["content"] = f"🎤 {transcript}"
            break

    return new_history, audio_out


def on_reset_interview() -> Tuple[List, Optional[str], str]:
    """重置面试，清空对话历史"""
    global _interviewer
    if _interviewer:
        _interviewer.reset()
    return [], None, "✅ 面试已重置，请重新上传简历或直接开始"


# ════════════════════════════════════════════════════════════
#   Gradio 界面布局
# ════════════════════════════════════════════════════════════
CSS = """
/* 主题色：冷峻深灰 + 警示红 */
.interviewer-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 16px;
    text-align: center;
    color: white;
}
.interviewer-header h1 { color: #e94560; margin: 0; font-size: 2em; }
.interviewer-header p  { color: #a8b2d8; margin: 8px 0 0 0; }
.status-box { font-size: 13px; color: #666; }
.resume-info { background: #f8f9fa; border-radius: 8px; padding: 12px; font-size: 13px; }
"""

with gr.Blocks(
    title="AI 毒舌面试官",
    css=CSS,
    theme=gr.themes.Default(
        primary_hue=gr.themes.colors.red,
        neutral_hue=gr.themes.colors.slate,
    ),
) as demo:

    # ── 标题区 ────────────────────────────────────────────
    gr.HTML("""
    <div class="interviewer-header">
        <h1>🎯 AI 毒舌面试官</h1>
        <p>LLM 领域深度拷问引擎 · 由 Qwen2.5 + SFT/DPO 驱动 · RAG 知识增强</p>
    </div>
    """)

    with gr.Row():
        # ── 左侧控制面板 ──────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### ⚙️ 系统设置")

            model_path_input = gr.Textbox(
                label="模型路径",
                value="./checkpoints/dpo_output",
                placeholder="./checkpoints/dpo_output 或 Qwen/Qwen2.5-0.5B-Instruct",
                info="DPO 微调后的模型路径（未训练时自动使用 Qwen2.5-0.5B-Instruct）",
            )
            init_btn = gr.Button("🚀 初始化系统", variant="primary", size="sm")
            init_status = gr.Textbox(
                label="系统状态",
                value="请点击「初始化系统」",
                lines=3,
                interactive=False,
                elem_classes=["status-box"],
            )

            gr.Markdown("### 📄 简历上传")
            resume_file = gr.File(
                label="上传简历 PDF",
                file_types=[".pdf"],
                type="filepath",
            )
            start_btn = gr.Button("🎤 开始面试", variant="primary")

            gr.Markdown("### 🔊 语音设置")
            voice_selector = gr.Dropdown(
                label="面试官声音",
                choices=list(INTERVIEWER_VOICES.keys()),
                value="冷酷男声（默认）",
            )
            enable_tts = gr.Checkbox(
                label="启用语音播报",
                value=False,
                info="可选 Edge-TTS(在线) 或 Piper(本地离线)",
            )
            tts_engine_selector = gr.Dropdown(
                label="TTS 引擎",
                choices=["Edge-TTS（在线）", "Piper（本地离线）"],
                value="Edge-TTS（在线）",
            )
            local_tts_model_input = gr.Textbox(
                label="本地 TTS 模型路径（Piper）",
                value=LOCAL_TTS_MODEL_DEFAULT,
                placeholder="./models/tts/zh_CN-huayan-medium.onnx",
                info="仅在 Piper 模式生效",
            )

            resume_info_box = gr.Textbox(
                label="简历解析信息",
                value="",
                lines=4,
                interactive=False,
                elem_classes=["resume-info"],
            )

        # ── 右侧聊天区 ────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 💬 面试对话")

            chatbot = gr.Chatbot(
                label="",
                height=480,
                type="messages",
                bubble_full_width=False,
                avatar_images=(
                    None,                  # 用户头像（None=默认）
                    "https://api.dicebear.com/7.x/bottts/svg?seed=interviewer",  # 面试官头像
                ),
                show_copy_button=True,
            )

            # 语音输出
            tts_audio = gr.Audio(
                label="🔊 面试官语音",
                type="filepath",
                autoplay=True,
                visible=True,
                interactive=False,
            )

            # 文字输入区
            with gr.Row():
                text_input = gr.Textbox(
                    label="💬 文字回答",
                    placeholder="输入你的回答，按 Enter 提交...",
                    scale=4,
                    lines=3,
                    max_lines=6,
                )
                submit_btn = gr.Button("提交", variant="primary", scale=1, size="lg")

            # 语音输入区
            with gr.Row():
                audio_input = gr.Audio(
                    label="🎙️ 语音回答（按住录音）",
                    sources=["microphone"],
                    type="filepath",
                    scale=3,
                )
                voice_submit_btn = gr.Button(
                    "提交语音", variant="secondary", scale=1, size="sm"
                )

            # 操作按钮
            with gr.Row():
                reset_btn = gr.Button("🔄 重置面试", size="sm")
                status_label = gr.Textbox(
                    value="等待开始",
                    label="",
                    interactive=False,
                    scale=3,
                    elem_classes=["status-box"],
                )

    # ── 使用说明 ──────────────────────────────────────────
    with gr.Accordion("📖 使用说明 & 训练流程", open=False):
        gr.Markdown("""
        ### 完整使用流程

        **第一步：准备训练数据**
        ```bash
        python data/generate_interviewer_data.py
        ```

        **第二步：SFT 监督微调（注入毒舌风格）**
        ```bash
        python sft_train.py
        # 产出：./checkpoints/sft_output
        ```

        **第三步：DPO 偏好对齐（强化深度追问偏好）**
        ```bash
        python dpo_train.py
        # 产出：./checkpoints/dpo_output
        ```

        **第四步：构建 RAG 知识库**
        ```bash
        python rag/build_kb.py
        # 产出：./rag_db
        ```

        **第五步：启动面试官**
        ```bash
        python app.py
        ```

        ---

        ### 系统架构

        ```
        PDF 简历 → PyMuPDF 解析 → 技术栈提取
                                        ↓
        候选人语音 → Faster-Whisper STT → 文字
                                        ↓
                    RAG 检索（ChromaDB） → LLM 推理（Qwen2.5+SFT+DPO） → 追问
                                                                         ↓
                                                          Edge-TTS → 面试官语音
        ```

        ### 模型加载优先级
        1. `./checkpoints/dpo_output`（DPO 完训后最优）
        2. `./checkpoints/sft_output`（仅 SFT，风格注入但偏好未对齐）
        3. `Qwen/Qwen2.5-0.5B-Instruct`（base 模型 + System Prompt）
        """)

    # ════════════════════════════════════════════════════════
    #   事件绑定
    # ════════════════════════════════════════════════════════

    init_btn.click(
        fn=on_init_system,
        inputs=[model_path_input],
        outputs=[init_status, status_label],
    )

    start_btn.click(
        fn=on_upload_resume,
        inputs=[
            resume_file,
            model_path_input,
            voice_selector,
            enable_tts,
            tts_engine_selector,
            local_tts_model_input,
        ],
        outputs=[chatbot, tts_audio, resume_info_box, status_label],
    )

    # 文字提交（按钮 or 回车）
    submit_fn_inputs  = [
        text_input,
        chatbot,
        model_path_input,
        enable_tts,
        tts_engine_selector,
        local_tts_model_input,
    ]
    submit_fn_outputs = [chatbot, tts_audio, text_input]

    submit_btn.click(
        fn=on_text_submit,
        inputs=submit_fn_inputs,
        outputs=submit_fn_outputs,
    )
    text_input.submit(
        fn=on_text_submit,
        inputs=submit_fn_inputs,
        outputs=submit_fn_outputs,
    )

    # 语音提交
    voice_submit_btn.click(
        fn=on_voice_submit,
        inputs=[
            audio_input,
            chatbot,
            model_path_input,
            enable_tts,
            tts_engine_selector,
            local_tts_model_input,
        ],
        outputs=[chatbot, tts_audio],
    )

    # 重置
    reset_btn.click(
        fn=on_reset_interview,
        inputs=[],
        outputs=[chatbot, tts_audio, status_label],
    )


# ════════════════════════════════════════════════════════════
#   启动
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AI 毒舌面试官")
    parser.add_argument("--host",   default="0.0.0.0", help="监听地址")
    parser.add_argument("--port",   type=int, default=7860, help="监听端口")
    parser.add_argument("--share",  action="store_true",   help="生成公网 share 链接")
    parser.add_argument("--debug",  action="store_true",   help="开启 Debug 模式")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    print("=" * 60)
    print("  🎯 AI 毒舌面试官 启动中...")
    print(f"  访问地址: http://localhost:{args.port}")
    print("=" * 60)

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        favicon_path=None,
    )
