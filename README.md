# indic-nanogpt

A Marathi + Hindi GPT language model trained **from scratch**: data pipeline, tokenizer,
model, multi-GPU pre-training, evaluation, quantization and an OpenAI-compatible API.
Everything is plain PyTorch with no model library, so every component can be read and explained.

| Stage | What it does | File |
|---|---|---|
| Data | Wikipedia (mr, hi) → Unicode NFC normalization, PII scrubbing, language ID, quality filters, exact + MinHash-LSH dedup, data card | `data/prepare.py` |
| Tokenizer | 16k SentencePiece BPE with byte fallback; fertility (tokens/word) per language; lossless round-trip check | `tokenizer/train_tokenizer.py` |
| Model | Decoder-only transformer: RoPE, RMSNorm, SwiGLU, grouped-query attention, tied embeddings, `scaled_dot_product_attention` | `model.py` |
| Training | DDP via `torchrun`, fp16/bf16 autocast + GradScaler, grad accumulation, cosine LR with warmup, grad clipping, non-finite-step guard, checkpoint/resume, JSONL + optional W&B logging | `train.py` |
| Evaluation | Per-language perplexity and bits-per-character (sliding window), generation samples | `eval.py` |
| Optimization | FP32 vs dynamic INT8: size, CPU latency, quality | `quantize.py` |
| Serving | FastAPI `/v1/completions` (OpenAI-compatible), `/v1/models`, `/health` | `serve.py` |

## Model

| Preset | Layers | d_model | Heads (Q / KV) | Context | Params (non-embedding / total) |
|---|---|---|---|---|---|
| `small` | 8 | 512 | 8 / 4 | 512 | 23.6M / 31.8M |
| `base` | 12 | 768 | 12 / 4 | 1024 | 75.5M / 87.8M |

Totals assume a 16k vocabulary.

## Results

> Filled in from `out/small/*.json` after the Kaggle run (2× T4, DDP).

| Metric | Marathi | Hindi |
|---|---|---|
| Tokenizer fertility, indic_bpe (tokens/word) | – | – |
| Tokenizer fertility, GPT-2 (tokens/word) | – | – |
| Held-out perplexity | – | – |
| Held-out bits per character | – | – |

| Training | Value |
|---|---|
| Training tokens | – |
| Throughput (tokens/s, 2× T4) | – |
| Final validation loss | – |
| INT8 size / latency vs FP32 | – |

Loss curve: `out/small/loss_curve.png`

## Run it

**Smoke test (CPU, about 1 minute, no downloads):**
```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh
```

**Full run on Kaggle (GPU T4 ×2, Internet on):**
```bash
git clone https://github.com/Suraj1682/indic-nanogpt.git && cd indic-nanogpt
bash scripts/kaggle_run.sh
```

**Serve:**
```bash
CKPT=out/small/best.pt uvicorn serve:app --port 8000
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
     -d '{"prompt": "पुणे शहरात", "max_tokens": 60}'
```

## Design notes

- **Why a custom tokenizer:** GPT-2's byte-level BPE was trained mostly on English and splits Devanagari into many byte pieces, so the same text costs several times more tokens. `tokenizer_report.json` measures this per language.
- **Normalization:** NFC makes the precomposed and decomposed nukta forms (क़ vs क + ़) identical. ZWJ/ZWNJ are kept because they change how conjuncts render. SentencePiece normalization is set to `identity` so the tokenizer stays lossless.
- **Language ID:** a lightweight Devanagari-ratio plus function-word heuristic that is good enough for Wikipedia. For web crawls, swap in fastText `lid.176` or IndicLID.
- **Dedup:** exact SHA-1 on canonicalized text first, then MinHash-LSH on word 5-grams (Jaccard ≥ 0.8).
- **Mixed precision:** T4 GPUs have no bf16 support, so training uses fp16 with a dynamic GradScaler. Steps with a non-finite loss or gradient norm are skipped and counted rather than applied. On A100/H100 the script switches to bf16 automatically.
- **Attention kernel:** `F.scaled_dot_product_attention` uses FlashAttention on Ampere and newer GPUs, and the memory-efficient kernel on T4.
- **Evaluation:** perplexity depends on the tokenizer, so bits per character is reported as well. It is the fair way to compare against other models.

## Tests

`pytest tests` covers Unicode normalization, PII scrubbing, language ID, quality filters,
exact and fuzzy dedup, RoPE norm preservation, the causal mask (future tokens must not affect
earlier logits), and overfitting a single batch.

## Data and licence

Training text comes from Wikipedia (`wikimedia/wikipedia`, 20231101 snapshot), licensed CC BY-SA 4.0.
Source, filters and per-stage drop counts are recorded in `data/processed/data_card.json`.
The code is MIT-licensed.
