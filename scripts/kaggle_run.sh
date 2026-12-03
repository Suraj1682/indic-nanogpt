#!/usr/bin/env bash
# Full pipeline on a Kaggle notebook with "GPU T4 x2" and Internet turned on.
#   !git clone https://github.com/Suraj1682/indic-nanogpt.git && cd indic-nanogpt && bash scripts/kaggle_run.sh
# Expect roughly 3-4 hours end to end; check tokens/s in the first few log lines.
set -euo pipefail

pip install -q -r requirements.txt

# 1. Data: Marathi + Hindi Wikipedia -> cleaned, deduplicated JSONL + data card
python data/prepare.py --langs mr hi --max_docs 100000 --out_dir data/processed

# 2. Tokenizer: 16k BPE + fertility report, then encode to uint16 .bin
python tokenizer/train_tokenizer.py --data_dir data/processed --vocab_size 16000 --out_dir tokenizer/out
python tokenizer/encode.py --data_dir data/processed --tokenizer tokenizer/out/indic_bpe.model

# 3. Pre-train the 32M-parameter model on both T4s with DDP (fp16 + GradScaler; T4 has no bf16)
#    tokens/step = 32 x 512 x 8 = 131k; 4000 steps = ~524M tokens
torchrun --standalone --nproc_per_node=2 train.py \
  --preset small --data_dir data/processed --out_dir out/small \
  --batch_size 32 --grad_accum 8 --max_steps 4000 --warmup_steps 200 \
  --lr 6e-4 --min_lr 6e-5 --eval_interval 250

# 4. Evaluate, plot, quantize
python eval.py --ckpt out/small/best.pt --val data/processed/val.jsonl
python scripts/plot_loss.py --log out/small/train_log.jsonl --out out/small/loss_curve.png
python quantize.py --ckpt out/small/best.pt --val data/processed/val.jsonl

# Kaggle sessions are capped at 12h: if one ends early, rerun step 3 with --resume.
# Save out/small/{best.pt,*.json,*.png}, data/processed/data_card.json and
# tokenizer/out/{indic_bpe.model,tokenizer_report.json} as notebook output.
