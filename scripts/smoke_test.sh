#!/usr/bin/env bash
# Runs every stage on a tiny synthetic corpus on CPU in about a minute (no downloads).
set -euo pipefail
rm -rf smoke
python scripts/make_smoke_corpus.py smoke/raw
python data/prepare.py --local_glob "smoke/raw/*.jsonl" --val_frac 0.05 --out_dir smoke/processed
python tokenizer/train_tokenizer.py --data_dir smoke/processed --out_dir smoke/tok --vocab_size 600 > /dev/null 2>&1
python tokenizer/encode.py --data_dir smoke/processed --tokenizer smoke/tok/indic_bpe.model
torchrun --standalone --nproc_per_node=2 train.py --preset tiny --data_dir smoke/processed --out_dir smoke/out \
  --batch_size 8 --grad_accum 4 --max_steps 40 --eval_interval 20 --eval_iters 3 --warmup_steps 5 --lr 3e-3
python eval.py --ckpt smoke/out/best.pt --val smoke/processed/val.jsonl --max_new_tokens 10 > /dev/null
python quantize.py --ckpt smoke/out/best.pt --val smoke/processed/val.jsonl > /dev/null 2>&1
python -m pytest -q tests
echo "smoke test passed"
