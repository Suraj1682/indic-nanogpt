"""Pre-train the GPT on tokenized .bin shards. Single GPU, CPU, or multi-GPU DDP.

Single device:   python train.py --preset small --data_dir data/processed
Multi-GPU (DDP): torchrun --standalone --nproc_per_node=2 train.py --preset small --data_dir data/processed
Resume:          add --resume (picks up out_dir/ckpt.pt: model, optimizer, scaler, step, RNG)

Logs one JSON line per log interval to out_dir/train_log.jsonl
(step, train loss, val loss, lr, grad-norm, tokens/s, skipped steps).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import GPT, PRESETS, GPTConfig


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--out_dir", default="out/small")
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--block_size", type=int, default=None, help="override preset context length")
    p.add_argument("--dropout", type=float, default=0.0)
    # optimisation
    p.add_argument("--batch_size", type=int, default=16, help="micro-batch per GPU")
    p.add_argument("--grad_accum", type=int, default=8, help="total across all GPUs")
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--beta2", type=float, default=0.95)
    # bookkeeping
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wandb", default=None, help="W&B project name (optional)")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


class Batches:
    """Random contiguous windows from a memory-mapped uint16 token file."""

    def __init__(self, path, block_size, batch_size, device, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        assert len(self.data) > block_size + 1, f"{path} is shorter than one block"
        self.block, self.bs, self.device = block_size, batch_size, device
        self.rng = np.random.default_rng(seed)

    def next(self):
        ix = self.rng.integers(0, len(self.data) - self.block - 1, self.bs)
        x = torch.from_numpy(np.stack([self.data[i:i + self.block].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([self.data[i + 1:i + 1 + self.block].astype(np.int64) for i in ix]))
        if self.device.startswith("cuda"):
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


def lr_at(step, a):
    if step < a.warmup_steps:
        return a.lr * (step + 1) / a.warmup_steps
    progress = min(1.0, (step - a.warmup_steps) / max(1, a.max_steps - a.warmup_steps))
    return a.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (a.lr - a.min_lr)


def main():
    a = get_args()

    # ---- distributed setup -------------------------------------------------------------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    assert a.grad_accum % world == 0, "grad_accum must be divisible by number of GPUs"
    accum = a.grad_accum // world
    torch.manual_seed(a.seed + rank)
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    if a.dtype == "auto":  # T4 has no bf16 -> fp16 + GradScaler; A100/H100 -> bf16
        a.dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device_type == "cuda" else "float32"
    ptdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[a.dtype]
    amp = nullcontext() if device_type == "cpu" else torch.autocast(device_type=device_type, dtype=ptdtype)
    scaler = torch.amp.GradScaler(device_type, enabled=(a.dtype == "float16"))
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---- model ----------------------------------------------------------------------------
    with open(os.path.join(a.data_dir, "meta.json")) as f:
        meta = json.load(f)
    preset = dict(PRESETS[a.preset])
    if a.block_size:
        preset["block_size"] = a.block_size
    cfg = GPTConfig(vocab_size=meta["vocab_size"], dropout=a.dropout, **preset)

    os.makedirs(a.out_dir, exist_ok=True)
    ckpt_path = os.path.join(a.out_dir, "ckpt.pt")
    step, best_val = 0, float("inf")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if a.resume and os.path.exists(ckpt_path) else None
    if ckpt:
        cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizer(a.lr, a.weight_decay, (0.9, a.beta2), device_type)
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        if master:
            print(f"resumed from step {step}")
    raw_model = model
    if a.compile:
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device_type == "cuda" else None)

    tokens_per_step = a.batch_size * cfg.block_size * a.grad_accum
    if master:
        print(f"params: {raw_model.num_params()/1e6:.2f}M non-embedding, "
              f"{raw_model.num_params(False)/1e6:.2f}M total | world={world} dtype={a.dtype} "
              f"| tokens/step={tokens_per_step:,} | total tokens={tokens_per_step * a.max_steps/1e6:.1f}M "
              f"| train tokens available={meta['train_tokens']/1e6:.1f}M")
        with open(os.path.join(a.out_dir, "run_config.json"), "w") as f:
            json.dump({"args": vars(a), "model": cfg.to_dict(), "world_size": world}, f, indent=2)
    wandb = None
    if a.wandb and master:
        import wandb as _wandb
        wandb = _wandb
        wandb.init(project=a.wandb, config={**vars(a), **cfg.to_dict()})

    train = Batches(os.path.join(a.data_dir, "train.bin"), cfg.block_size, a.batch_size, device, a.seed + rank + step)
    val = Batches(os.path.join(a.data_dir, "val.bin"), cfg.block_size, a.batch_size, device, a.seed)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for name, src in (("train", train), ("val", val)):
            losses = torch.zeros(a.eval_iters)
            for i in range(a.eval_iters):
                x, y = src.next()
                with amp:
                    _, loss = model(x, y)
                losses[i] = loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    def save(path):
        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "config": cfg.to_dict(), "step": step,
                    "best_val": best_val, "meta": meta}, path)

    log_f = open(os.path.join(a.out_dir, "train_log.jsonl"), "a") if master else None
    skipped = 0
    x, y = train.next()
    t0 = time.time()
    while step < a.max_steps:
        lr = lr_at(step, a)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if step % a.eval_interval == 0 and step > 0:
            losses = evaluate()
            if ddp:  # average eval across ranks so every rank agrees on best_val
                t = torch.tensor([losses["train"], losses["val"]], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                losses = {"train": t[0].item(), "val": t[1].item()}
            if master:
                rec = {"step": step, "eval_train_loss": round(losses["train"], 4), "val_loss": round(losses["val"], 4),
                       "val_ppl": round(math.exp(losses["val"]), 2)}
                print(f"eval | step {step} | train {losses['train']:.4f} | val {losses['val']:.4f} | ppl {rec['val_ppl']}")
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                if wandb:
                    wandb.log(rec, step=step)
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    save(os.path.join(a.out_dir, "best.pt"))
                save(ckpt_path)

        total_loss = 0.0
        for micro in range(accum):
            if ddp:  # only all-reduce gradients on the last micro-step
                model.require_backward_grad_sync = micro == accum - 1
            with amp:
                _, loss = model(x, y)
                loss = loss / accum
            x, y = train.next()  # prefetch next batch while GPU works
            scaler.scale(loss).backward()
            total_loss += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip).item()
        if not math.isfinite(total_loss) or not math.isfinite(grad_norm):
            # loss spike / overflow guard: drop this update instead of corrupting the weights
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            step += 1
            continue
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % a.log_interval == 0 and master:
            dt = time.time() - t0
            t0 = time.time()
            rec = {"step": step, "loss": round(total_loss, 4), "lr": lr, "grad_norm": round(grad_norm, 4),
                   "tok_per_s": int(tokens_per_step * a.log_interval / dt), "skipped": skipped}
            print(f"step {step} | loss {total_loss:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | {rec['tok_per_s']:,} tok/s")
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if wandb:
                wandb.log(rec, step=step)

    losses = evaluate()
    if master:
        if losses["val"] < best_val:
            best_val = losses["val"]
            save(os.path.join(a.out_dir, "best.pt"))
        save(ckpt_path)
        final = {"step": step, "final_val_loss": round(losses["val"], 4), "final_val_ppl": round(math.exp(losses["val"]), 2),
                 "best_val_loss": round(best_val, 4), "skipped_steps": skipped}
        log_f.write(json.dumps(final) + "\n"); log_f.close()
        print(final)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
