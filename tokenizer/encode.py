"""Tokenize train/val JSONL into flat uint16 .bin files (EOS between documents) for
memory-mapped training. uint16 is enough for vocab sizes up to 65,535.

Example:
    python tokenizer/encode.py --data_dir data/processed --tokenizer tokenizer/out/indic_bpe.model
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import sentencepiece as spm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--tokenizer", default="tokenizer/out/indic_bpe.model")
    p.add_argument("--batch", type=int, default=1000)
    args = p.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    assert sp.get_piece_size() < 2 ** 16, "vocab too large for uint16"
    eos = sp.eos_id()
    meta = {"vocab_size": sp.get_piece_size(), "eos_id": eos, "tokenizer": os.path.abspath(args.tokenizer)}

    for split in ("train", "val"):
        out_path = os.path.join(args.data_dir, f"{split}.bin")
        n_tokens = 0
        with open(os.path.join(args.data_dir, f"{split}.jsonl"), encoding="utf-8") as f, open(out_path, "wb") as out:
            buf = []
            for line in f:
                buf.append(json.loads(line)["text"])
                if len(buf) == args.batch:
                    n_tokens += _write(sp, buf, eos, out)
                    buf = []
            if buf:
                n_tokens += _write(sp, buf, eos, out)
        meta[f"{split}_tokens"] = n_tokens
        print(f"{split}: {n_tokens:,} tokens -> {out_path}")

    with open(os.path.join(args.data_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def _write(sp, texts, eos, out):
    ids = []
    for doc in sp.encode(texts):
        ids.extend(doc)
        ids.append(eos)
    np.asarray(ids, dtype=np.uint16).tofile(out)
    return len(ids)


if __name__ == "__main__":
    main()
