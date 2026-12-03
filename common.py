"""Shared helpers: load a checkpoint + tokenizer, score text, generate."""
from __future__ import annotations

import json
import math

import sentencepiece as spm
import torch

from model import GPT, GPTConfig


def load(ckpt_path: str, tokenizer_path: str | None = None, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path or ckpt["meta"]["tokenizer"])
    return model, sp, ckpt


@torch.no_grad()
def score_docs(model, sp, docs, device="cpu", stride=None):
    """Return {lang: {"ppl", "bits_per_char", "tokens", "chars"}} over full documents.

    Long docs are scored with a sliding window (stride = half the context by default) so
    every token after the first is predicted with at least `block_size - stride` context.
    Bits-per-character is comparable across tokenizers; perplexity is not.
    """
    block = model.cfg.block_size
    stride = stride or block // 2
    agg = {}
    for d in docs:
        ids = sp.encode(d["text"]) + [sp.eos_id()]
        if len(ids) < 2:
            continue
        nll, n = 0.0, 0
        prev_end = 1
        for start in range(0, len(ids) - 1, stride):
            end = min(start + block, len(ids) - 1)
            x = torch.tensor([ids[start:end]], device=device)
            y = torch.tensor([ids[start + 1:end + 1]], device=device)
            logits, _ = model(x, y)
            lp = torch.log_softmax(logits.float(), -1).gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
            new_from = max(prev_end, start + 1) - (start + 1)  # only count tokens not scored yet
            nll -= lp[new_from:].sum().item()
            n += lp.numel() - new_from
            prev_end = end + 1
            if end == len(ids) - 1:
                break
        a = agg.setdefault(d.get("lang", "all"), {"nll": 0.0, "tokens": 0, "chars": 0})
        a["nll"] += nll
        a["tokens"] += n
        a["chars"] += len(d["text"])
    return {lang: {"ppl": round(math.exp(a["nll"] / a["tokens"]), 3),
                   "bits_per_char": round(a["nll"] / math.log(2) / a["chars"], 4),
                   "tokens": a["tokens"], "chars": a["chars"]} for lang, a in agg.items()}


def read_jsonl(path, limit=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


@torch.no_grad()
def complete(model, sp, prompt, max_new_tokens=100, temperature=0.8, top_k=50, device="cpu"):
    ids = torch.tensor([sp.encode(prompt)], device=device)
    out = model.generate(ids, max_new_tokens, temperature=temperature, top_k=top_k, eos_id=sp.eos_id())
    new = out[0, ids.size(1):].tolist()
    if sp.eos_id() in new:
        new = new[: new.index(sp.eos_id())]
    return sp.decode(new), len(new)
