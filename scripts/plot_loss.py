"""Plot train loss, validation loss and grad-norm from train_log.jsonl."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="out/small/train_log.jsonl")
    p.add_argument("--out", default="out/small/loss_curve.png")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.log)]
    tr = [(r["step"], r["loss"], r["grad_norm"]) for r in rows if "loss" in r]
    va = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot([s for s, _, _ in tr], [l for _, l, _ in tr], lw=1, alpha=0.7, label="train")
    if va:
        ax1.plot([s for s, _ in va], [l for _, l in va], "o-", label="validation")
    ax1.set_ylabel("cross-entropy loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot([s for s, _, _ in tr], [g for _, _, g in tr], lw=1, color="gray")
    ax2.set_ylabel("grad norm")
    ax2.set_xlabel("step")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
