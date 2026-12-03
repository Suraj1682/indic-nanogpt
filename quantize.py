"""Compare FP32 vs dynamic INT8 (Linear layers) on CPU: checkpoint size, generation
latency, and held-out quality. Writes quantization_report.json next to the checkpoint.

    python quantize.py --ckpt out/small/best.pt --val data/processed/val.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time

import torch

from common import load, read_jsonl, score_docs


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1e6, 2)


@torch.no_grad()
def latency_ms(model, sp, prompt="पुणे शहरात", new_tokens=64, runs=3):
    ids = torch.tensor([sp.encode(prompt)])
    model.generate(ids, 4)  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.time()
        model.generate(ids, new_tokens, top_k=1)
        times.append(time.time() - t0)
    return round(1000 * min(times) / new_tokens, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val", default="data/processed/val.jsonl")
    p.add_argument("--max_docs", type=int, default=200)
    a = p.parse_args()

    torch.manual_seed(0)
    model, sp, _ = load(a.ckpt, device="cpu")
    docs = read_jsonl(a.val, a.max_docs)
    q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    report = {}
    for name, m in (("fp32", model), ("int8_dynamic", q)):
        report[name] = {"size_MB": size_mb(m), "ms_per_token_cpu": latency_ms(m, sp), "heldout": score_docs(m, sp, docs)}
    out = os.path.join(os.path.dirname(a.ckpt), "quantization_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
