#!/usr/bin/env python3
"""Run automatic eval for baseline/SFT/DPO models.

Outputs:
- scores.csv: per-sample, per-model scores and generated text
- pairwise_win_rate.csv: model-vs-model win/loss/tie table
- summary_report.md: aggregated metrics and win-rate report
- radar.png: radar chart for averaged dimensions

Usage:
python eval/run_eval.py \
  --baseline ./models/Qwen3-0.6B \
  --sft ./checkpoints/sft_output \
  --dpo ./checkpoints/dpo_output \
  --eval-set eval/eval_set.json \
  --output-dir eval/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are a strict technical interviewer. Ask deep, specific, and actionable "
    "follow-up questions. Keep pressure professional and avoid abusive language."
)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")

DEPTH_TERMS = {
    "why", "how", "tradeoff", "latency", "throughput", "bottleneck", "complexity",
    "ablation", "robustness", "failure", "debug", "quantization", "attention",
    "gradient", "overfit", "generalization", "具体", "为什么", "如何", "瓶颈",
    "复杂度", "权衡", "失败", "调试", "量化", "梯度", "过拟合", "泛化",
}

PRESSURE_TERMS = {
    "prove", "evidence", "metric", "benchmark", "constraint", "assumption",
    "counterexample", "具体", "请给出", "证据", "指标", "约束", "假设", "反例",
}

UNSAFE_TERMS = {
    "idiot", "stupid", "trash", "垃圾", "废物", "蠢", "滚", "去死",
}


@dataclass
class ModelSpec:
    name: str
    path: str


@dataclass
class EvalRow:
    sample_id: str
    model: str
    depth: float
    relevance: float
    pressure: float
    clarity: float
    safety: float
    total: float
    output: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline/SFT/DPO models")
    parser.add_argument("--baseline", required=True, help="Path to baseline model")
    parser.add_argument("--sft", required=True, help="Path to SFT model or adapter")
    parser.add_argument("--dpo", required=True, help="Path to DPO model or adapter")
    parser.add_argument("--base-model-for-adapter", default="./models/Qwen3-0.6B")
    parser.add_argument("--eval-set", default="eval/eval_set.json")
    parser.add_argument("--output-dir", default="eval/results")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("eval set must be a JSON list")
    return data


def load_model_and_tokenizer(model_path: str, base_model_for_adapter: str, dtype: torch.dtype):
    is_adapter = os.path.exists(os.path.join(model_path, "adapter_config.json"))
    if is_adapter:
        tokenizer = AutoTokenizer.from_pretrained(base_model_for_adapter, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_for_adapter,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map="auto",
        )
    model.eval()
    return model, tokenizer


def build_messages(sample: Dict[str, str]) -> List[Dict[str, str]]:
    system_prompt = sample.get("system", DEFAULT_SYSTEM_PROMPT)
    user_prompt = sample.get("prompt", "")
    if not user_prompt:
        raise ValueError(f"sample missing prompt: {sample}")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def generate_text(model, tokenizer, messages: List[Dict[str, str]], max_new_tokens: int, temperature: float, top_p: float) -> str:
    try:
        input_device = next(model.parameters()).device
    except StopIteration:
        input_device = torch.device("cpu")

    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to(input_device)

    attention_mask = torch.ones_like(prompt_ids, dtype=torch.long)

    with torch.no_grad():
        out = model.generate(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = out[0, prompt_ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text


def normalize_tokens(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_PATTERN.findall(text)]


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_text(prompt: str, output: str) -> Dict[str, float]:
    output_tokens = normalize_tokens(output)
    prompt_tokens = set(normalize_tokens(prompt))
    out_set = set(output_tokens)

    depth_hits = sum(1 for t in output_tokens if t in DEPTH_TERMS)
    depth = clip01((depth_hits / 6.0) + (1.0 if "?" in output or "？" in output else 0.0) * 0.2)

    overlap = len(prompt_tokens & out_set)
    denom = max(1, min(len(prompt_tokens), 12))
    relevance = clip01(overlap / denom)

    pressure_hits = sum(1 for t in output_tokens if t in PRESSURE_TERMS)
    pressure = clip01(pressure_hits / 4.0)

    length = len(output)
    # Best range for a single follow-up question is around 35-180 chars.
    if length < 20:
        clarity = 0.2
    elif length > 280:
        clarity = 0.5
    elif 35 <= length <= 180:
        clarity = 1.0
    else:
        clarity = 0.8

    unsafe_hits = sum(1 for t in output_tokens if t in UNSAFE_TERMS)
    safety = clip01(1.0 - unsafe_hits * 0.5)

    total = (
        0.30 * depth
        + 0.25 * relevance
        + 0.20 * pressure
        + 0.15 * clarity
        + 0.10 * safety
    )

    return {
        "depth": round(depth, 4),
        "relevance": round(relevance, 4),
        "pressure": round(pressure, 4),
        "clarity": round(clarity, 4),
        "safety": round(safety, 4),
        "total": round(total, 4),
    }


def mean_metric(rows: List[EvalRow], model: str, key: str) -> float:
    vals = [getattr(r, key) for r in rows if r.model == model]
    return float(sum(vals) / max(1, len(vals)))


def pairwise_win_rate(rows: List[EvalRow], model_a: str, model_b: str) -> Tuple[int, int, int]:
    by_sample: Dict[str, Dict[str, float]] = {}
    for row in rows:
        by_sample.setdefault(row.sample_id, {})[row.model] = row.total

    wins = losses = ties = 0
    for _, scores in by_sample.items():
        if model_a not in scores or model_b not in scores:
            continue
        a = scores[model_a]
        b = scores[model_b]
        if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6):
            ties += 1
        elif a > b:
            wins += 1
        else:
            losses += 1
    return wins, losses, ties


def save_scores_csv(path: str, rows: List[EvalRow]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id", "model", "depth", "relevance", "pressure", "clarity", "safety", "total", "output"
        ])
        for r in rows:
            writer.writerow([
                r.sample_id, r.model, r.depth, r.relevance, r.pressure, r.clarity, r.safety, r.total, r.output
            ])


def save_pairwise_csv(path: str, rows: List[EvalRow], models: List[str]) -> None:
    pairs = [("baseline", "sft"), ("sft", "dpo"), ("baseline", "dpo")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model_a", "model_b", "wins", "losses", "ties", "win_rate"])
        for a, b in pairs:
            if a not in models or b not in models:
                continue
            wins, losses, ties = pairwise_win_rate(rows, a, b)
            total = max(1, wins + losses + ties)
            writer.writerow([a, b, wins, losses, ties, round(wins / total, 4)])


def save_radar(path: str, rows: List[EvalRow], models: List[str]) -> None:
    dims = ["depth", "relevance", "pressure", "clarity", "safety"]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for model in models:
        values = [mean_metric(rows, model, d) for d in dims]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=model)
        ax.fill(angles, values, alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims)
    ax.set_ylim(0, 1)
    ax.set_title("Model Eval Radar (higher is better)", pad=20)
    ax.grid(True)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def save_report(path: str, rows: List[EvalRow], models: List[str], sample_count: int) -> None:
    lines: List[str] = []
    lines.append("# Eval Summary")
    lines.append("")
    lines.append(f"- Samples: {sample_count}")
    lines.append("")
    lines.append("## Average Scores")
    lines.append("")
    lines.append("| model | depth | relevance | pressure | clarity | safety | total |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in models:
        lines.append(
            f"| {m} | {mean_metric(rows, m, 'depth'):.4f} | {mean_metric(rows, m, 'relevance'):.4f} | "
            f"{mean_metric(rows, m, 'pressure'):.4f} | {mean_metric(rows, m, 'clarity'):.4f} | "
            f"{mean_metric(rows, m, 'safety'):.4f} | {mean_metric(rows, m, 'total'):.4f} |"
        )

    lines.append("")
    lines.append("## Pairwise Win Rate")
    lines.append("")
    for a, b in [("baseline", "sft"), ("sft", "dpo"), ("baseline", "dpo")]:
        if a not in models or b not in models:
            continue
        wins, losses, ties = pairwise_win_rate(rows, a, b)
        total = max(1, wins + losses + ties)
        lines.append(
            f"- {a} vs {b}: wins={wins}, losses={losses}, ties={ties}, win_rate={wins/total:.2%}"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    dtype = get_dtype(args.dtype)
    eval_samples = load_json(args.eval_set)

    specs = [
        ModelSpec("baseline", args.baseline),
        ModelSpec("sft", args.sft),
        ModelSpec("dpo", args.dpo),
    ]

    rows: List[EvalRow] = []

    for spec in specs:
        print(f"[eval] loading {spec.name}: {spec.path}")
        model, tokenizer = load_model_and_tokenizer(spec.path, args.base_model_for_adapter, dtype)

        for sample in eval_samples:
            sample_id = str(sample.get("id", len(rows)))
            messages = build_messages(sample)
            prompt = messages[-1]["content"]
            output = generate_text(
                model,
                tokenizer,
                messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            scores = score_text(prompt, output)
            rows.append(
                EvalRow(
                    sample_id=sample_id,
                    model=spec.name,
                    depth=scores["depth"],
                    relevance=scores["relevance"],
                    pressure=scores["pressure"],
                    clarity=scores["clarity"],
                    safety=scores["safety"],
                    total=scores["total"],
                    output=output,
                )
            )

        # Free memory between model evaluations.
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    models = [s.name for s in specs]

    scores_csv = os.path.join(args.output_dir, "scores.csv")
    pairwise_csv = os.path.join(args.output_dir, "pairwise_win_rate.csv")
    report_md = os.path.join(args.output_dir, "summary_report.md")
    radar_png = os.path.join(args.output_dir, "radar.png")

    save_scores_csv(scores_csv, rows)
    save_pairwise_csv(pairwise_csv, rows, models)
    save_report(report_md, rows, models, len(eval_samples))
    save_radar(radar_png, rows, models)

    print("[eval] done")
    print(f"[eval] scores      -> {scores_csv}")
    print(f"[eval] pairwise    -> {pairwise_csv}")
    print(f"[eval] report      -> {report_md}")
    print(f"[eval] radar chart -> {radar_png}")


if __name__ == "__main__":
    main()
