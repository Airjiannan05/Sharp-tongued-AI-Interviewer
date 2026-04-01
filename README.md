# AI 毒舌面试官 (LLM 领域深度拷问引擎)

一个面向 LLM/大模型面试场景的完整项目：
- 纯 PyTorch 手写 SFT + DPO 训练（无 Trainer/TRL/LLaMA-Factory）
- RAG 检索增强（ChromaDB）
- 多模态输入输出（PDF 简历解析、语音识别、语音合成）
- Gradio Web UI 一站式面试体验

## 项目亮点

- 极简训练范式：`for epoch -> forward -> backward -> step`，核心数学逻辑透明。
- 精确 Mask 训练：SFT 只对 assistant 回复计算 loss，prompt 全部置 `-100`。
- 手搓 DPO：手写 log-prob gather 与 DPO loss，完整可读。
- AMD ROCm 友好：使用 `attn_implementation="sdpa"`，不依赖 flash_attn。
- 面试场景化：风格偏“犀利追问 + 找漏洞 + 逼近底层原理”。

## 系统架构

1. 多模态感知层 (Input)
- PDF：`PyMuPDF` 解析简历。
- 语音：`Faster-Whisper` 实时转写候选人回答。

2. RAG 知识层 (Brain-Memory)
- `ChromaDB` 本地向量库。
- 从简历技术栈和对话关键词检索高价值 LLM 知识片段。

3. 核心思考层 (Brain-Logic)
- 基座模型：`Qwen/Qwen3-0.6B`（实际参数量约 0.8B）。
- 训练策略：先 SFT 注入风格，再 DPO 强化偏好。

4. 多模态输出层 (Output)
- 文本追问：模型生成。
- 语音播报：`Edge-TTS` 合成“冷酷面试官”风格语音。

## 项目结构

```text
.
├── app.py                         # Gradio UI 入口
├── sft_train.py                   # SFT 训练脚本（纯 PyTorch）
├── dpo_train.py                   # DPO 训练脚本（纯 PyTorch）
├── requirements.txt               # 项目依赖
├── setup_env.sh                   # conda + pip 一键环境脚本
├── data/
│   └── generate_interviewer_data.py   # 生成 SFT/DPO 面试数据
├── pipeline/
│   ├── __init__.py
│   ├── interviewer.py             # 核心推理引擎
│   ├── resume_parser.py           # 简历解析
│   └── speech_io.py               # STT/TTS
└── rag/
    ├── __init__.py
    ├── build_kb.py                # 构建知识库
    └── retriever.py               # 检索器
```

## 环境要求

- OS: Linux
- Python: 3.10+
- GPU: AMD 7900XT (20GB) + ROCm（推荐）
- 也支持 CPU 模式（速度慢）

## 快速开始

### 1. 配置环境

方式 A（推荐，隔离环境）：

```bash
bash setup_env.sh
conda activate interviewer
```

方式 B（你当前已有 `qwen_omni` 环境）：

```bash
conda activate qwen_omni
pip install -r requirements.txt
```

### 2. 生成训练数据

```bash
python data/generate_interviewer_data.py
```

会生成：
- `data/sft_interviewer.json`
- `data/dpo_interviewer.json`

### 3. 进行 SFT 训练

```bash
python sft_train.py
```

默认关键配置（`sft_train.py`）：
- 基座模型：`Qwen/Qwen3-0.6B`
- 数据：`data/sft_interviewer.json`
- 输出：`./checkpoints/sft_output`

### 4. 进行 DPO 训练

```bash
python dpo_train.py
```

默认关键配置（`dpo_train.py`）：
- SFT 模型：`./checkpoints/sft_output`
- 数据：`data/dpo_interviewer.json`
- 输出：`./checkpoints/dpo_output`

### 5. 构建 RAG 知识库

```bash
python rag/build_kb.py
```

输出目录：`./rag_db`

### 6. 启动 Web UI

```bash
python app.py
```

浏览器打开：`http://localhost:7860`

## 使用说明（UI）

1. 点击“初始化系统”（可填写模型路径）。
2. 上传 PDF 简历（可选，但建议上传）。
3. 点击“开始面试”。
4. 使用文字或语音回答问题。
5. 可开启 TTS，让面试官语音播报追问。

## 模型加载逻辑

`pipeline/interviewer.py` 中：
- 优先加载你在 UI 中填写的路径（如 `./checkpoints/dpo_output`）。
- 若路径不存在或没有 `config.json`，自动回退到：
  - `Qwen/Qwen3-0.6B`

此外，推理阶段已设置：
- `enable_thinking=False`（关闭 Qwen3 思维链输出，直接给面试追问）

## 核心训练细节

### SFT
- 数据格式：多轮对话 `system/user/assistant`。
- ChatML 拼接后，仅 assistant 回复参与 loss。
- `labels` 中 prompt 位置全部置 `-100`。

### DPO
- 双模型：`policy`（训练）+ `reference`（冻结）。
- 通过 `gather` 提取 token-level log-prob。
- 仅对 response 部分累加概率，忽略 prompt。
- 损失函数：

```text
L = -log(sigmoid(beta * margin))
margin = (log πθ(chosen)-log πref(chosen)) - (log πθ(rejected)-log πref(rejected))
```

## 常见问题

### 1) 下载模型慢/失败
- 建议使用国内镜像或 ModelScope。
- 也可先用本地已有模型路径启动 UI。

### 2) OOM 显存不足
- 降低 `batch_size`。
- 增加 `gradient_accumulation`。
- 降低 `max_length`。

### 3) RAG 未生效
- 先执行 `python rag/build_kb.py`。
- 查看 UI 初始化状态是否显示“RAG 知识库已就绪”。

### 4) 语音功能不可用
- `Faster-Whisper` 依赖 `ffmpeg`。
- `Edge-TTS` 需要网络连接。

## 版本与兼容性建议

- PyTorch: ROCm 版本（与你本机 ROCm 对齐）
- Transformers: `>=4.45.0`
- Gradio: 当前项目已在 `5.x` 版本下验证可运行

## 免责声明

本项目用于技术训练与面试模拟。面试风格偏高压和“找漏洞”，请在合适场景使用。
