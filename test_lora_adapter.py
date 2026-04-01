#!/usr/bin/env python
"""
=============================================================
LoRA Adapter 加载与推理测试
=============================================================
演示如何使用 SFT 训练出的 LoRA adapter 进行推理
用法：python test_lora_adapter.py
=============================================================
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 配置
BASE_MODEL = "./models/Qwen3-0.6B"
ADAPTER_PATH = "./checkpoints/sft_output"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

def load_model_with_lora(base_model_path: str, adapter_path: str) -> tuple:
    """
    加载基模型 + LoRA adapter
    
    返回：(model, tokenizer)
    """
    print(f"[1/3] 加载基模型: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
        trust_remote_code=True,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    
    if DEVICE == "cpu":
        model = model.to(DEVICE)
    
    print(f"[2/3] 加载 LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_length: int = 256) -> str:
    """生成回复"""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response


def test_system_prompt():
    """测试系统 prompt（毒舌面试官模式）"""
    print("\n" + "="*60)
    print("测试 1: 系统 Prompt + 用户问题")
    print("="*60)
    
    model, tokenizer = load_model_with_lora(BASE_MODEL, ADAPTER_PATH)
    
    # 毒舌面试官的 system prompt
    system = """你是一个严苛的技术面试官。你的任务是评估候选人的深度学习理论知识。
你需要提出刁钻、深入的问题，不满足肤浅的答案。
如果候选人的回答不足够深入，你会进一步追问。
保持职业但犀利的态度。"""
    
    user_question = "请问什么是 Attention 机制？"
    
    # 构造 ChatML 格式
    prompt = f"""<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user_question}<|im_end|>
<|im_start|>assistant
"""
    
    print(f"\n[System]\n{system}\n")
    print(f"[User]\n{user_question}\n")
    
    response = generate_response(model, tokenizer, prompt, max_length=512)
    print(f"[Assistant]\n{response}\n")


def test_multi_turn_dialogue():
    """测试多轮对话"""
    print("\n" + "="*60)
    print("测试 2: 多轮对话模拟")
    print("="*60)
    
    model, tokenizer = load_model_with_lora(BASE_MODEL, ADAPTER_PATH)
    
    system = """你是一个严苛的技术面试官，专注于深度学习。
你会评估候选人对 LLM 训练技术的理解。"""
    
    conversation = [
        ("user", "请解释什么是 KV Cache？"),
        ("assistant", "KV Cache 是在推理过程中缓存已计算的 Key 和 Value..."),
        ("user", "但这样会不会占用太多显存？"),
    ]
    
    # 构造多轮对话的 ChatML 格式
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n"
    for role, content in conversation:
        prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    
    print(f"\n[System]\n{system}\n")
    for role, content in conversation:
        print(f"[{role.capitalize()}]\n{content}\n")
    
    response = generate_response(model, tokenizer, prompt, max_length=512)
    print(f"[Assistant]\n{response}\n")


def test_adapter_size():
    """测试 adapter 文件大小"""
    import os
    
    print("\n" + "="*60)
    print("测试 3: Adapter 文件分析")
    print("="*60)
    
    adapter_model_path = os.path.join(ADAPTER_PATH, "adapter_model.bin")
    adapter_config_path = os.path.join(ADAPTER_PATH, "adapter_config.json")
    
    if os.path.exists(adapter_model_path):
        size_mb = os.path.getsize(adapter_model_path) / (1024 * 1024)
        print(f"\n✓ adapter_model.bin: {size_mb:.1f} MB")
    
    if os.path.exists(adapter_config_path):
        size_kb = os.path.getsize(adapter_config_path) / 1024
        print(f"✓ adapter_config.json: {size_kb:.1f} KB")
    
    print("\n💡 完整模型大小对比:")
    print(f"  • LoRA Adapter: ~10-20 MB")
    print(f"  • 完整模型: ~2.4 GB（600M params × 4 bytes)")
    print(f"  • 节省: ~99% 的存储空间！")


def main():
    print("\n" + "="*60)
    print("🚀 LoRA Adapter 加载与推理测试")
    print("="*60)
    
    import os
    
    # 检查必要文件
    if not os.path.exists(BASE_MODEL):
        print(f"❌ 错误：基模型不存在 {BASE_MODEL}")
        return
    
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ 错误：Adapter 路径不存在 {ADAPTER_PATH}")
        print(f"   请先运行 SFT 训练（use_lora=True）")
        return
    
    # 检查 adapter 文件
    adapter_config = os.path.join(ADAPTER_PATH, "adapter_config.json")
    if not os.path.exists(adapter_config):
        print(f"❌ 错误：adapter_config.json 不存在")
        print(f"   这通常意味着 SFT 没有启用 LoRA（use_lora=False）")
        return
    
    print(f"\n✓ 检查通过")
    print(f"  • 基模型: {BASE_MODEL}")
    print(f"  • Adapter: {ADAPTER_PATH}")
    print(f"  • 设备: {DEVICE}")
    print(f"  • 精度: {DTYPE}")
    
    try:
        # 运行测试
        test_system_prompt()
        test_multi_turn_dialogue()
        test_adapter_size()
        
        print("\n" + "="*60)
        print("✅ 所有测试通过！")
        print("="*60)
        print("\n💡 后续步骤：")
        print("  1. 修改 sft_train.py 的 System Prompt（pipeline/interviewer.py）")
        print("  2. 运行 DPO 训练（dpo_train.py，自动加载此 adapter）")
        print("  3. 在推理时加载 adapter（见本脚本示例）")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
