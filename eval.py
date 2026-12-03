"""Evaluate a checkpoint: per-language perplexity and bits-per-character on held-out docs,
plus generation samples. Writes out_dir/eval_report.json.

    python eval.py --ckpt out/small/best.pt --val data/processed/val.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from common import complete, load, read_jsonl, score_docs

PROMPTS = {
    "mr": ["महाराष्ट्राची राजधानी", "पुणे शहरात", "मराठी भाषा"],
    "hi": ["भारत की राजधानी", "गंगा नदी", "हिंदी साहित्य में"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val", default="data/processed/val.jsonl")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--max_docs", type=int, default=500)
    p.add_argument("--max_new_tokens", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    model, sp, ckpt = load(a.ckpt, a.tokenizer, device)
    docs = read_jsonl(a.val, a.max_docs)
    report = {"checkpoint": a.ckpt, "step": ckpt["step"], "params_non_embedding_M": round(model.num_params() / 1e6, 2),
              "heldout": score_docs(model, sp, docs, device), "samples": {}}
    for lang, prompts in PROMPTS.items():
        report["samples"][lang] = [{"prompt": pr, "completion": complete(model, sp, pr, a.max_new_tokens, device=device)[0]}
                                   for pr in prompts]
    out = os.path.join(os.path.dirname(a.ckpt), "eval_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
