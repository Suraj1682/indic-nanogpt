"""Train a SentencePiece BPE tokenizer on the cleaned corpus and measure its fertility.

Fertility = tokens per whitespace word (lower is better: cheaper training/inference and
more text per context window). We compare against GPT-2's byte-level BPE, which was
trained almost entirely on English and fragments Devanagari badly.

Example:
    python tokenizer/train_tokenizer.py --data_dir data/processed --vocab_size 16000
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

import sentencepiece as spm


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def fertility(encode, docs):
    by_lang = defaultdict(lambda: [0, 0])
    for d in docs:
        n_words = len(d["text"].split())
        if n_words == 0:
            continue
        by_lang[d["lang"]][0] += len(encode(d["text"]))
        by_lang[d["lang"]][1] += n_words
    return {lang: round(t / w, 3) for lang, (t, w) in by_lang.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--out_dir", default="tokenizer/out")
    p.add_argument("--vocab_size", type=int, default=16000)
    p.add_argument("--model_type", default="bpe", choices=["bpe", "unigram"])
    p.add_argument("--max_sentences", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # SentencePiece trains on lines; write a sampled line file.
    lines = [l for d in read_jsonl(os.path.join(args.data_dir, "train.jsonl"))
             for l in d["text"].split("\n") if l.strip()]
    random.Random(args.seed).shuffle(lines)
    train_txt = os.path.join(args.out_dir, "spm_train.txt")
    with open(train_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[: args.max_sentences]))

    prefix = os.path.join(args.out_dir, "indic_bpe")
    spm.SentencePieceTrainer.train(
        input=train_txt,
        model_prefix=prefix,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=0.9995,   # keep rare Devanagari signs instead of mapping them to <unk>
        byte_fallback=True,           # any unseen character still round-trips via bytes
        normalization_rule_name="identity",  # we already NFC-normalized; don't let SPM re-normalize
        split_digits=True,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        num_threads=os.cpu_count(),
        input_sentence_size=args.max_sentences,
        shuffle_input_sentence=True,
    )
    os.remove(train_txt)

    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    val_docs = list(read_jsonl(os.path.join(args.data_dir, "val.jsonl")))
    report = {"vocab_size": args.vocab_size, "model_type": args.model_type,
              "fertility_tokens_per_word": {
                  "indic_bpe": fertility(sp.encode, val_docs),
                  # byte-level floor: what a tokenizer with no Devanagari merges would pay
                  "utf8_bytes": fertility(lambda s: s.encode("utf-8"), val_docs)}}
    try:
        import tiktoken
        gpt2 = tiktoken.get_encoding("gpt2")
        report["fertility_tokens_per_word"]["gpt2"] = fertility(gpt2.encode_ordinary, val_docs)
    except Exception as e:  # offline: tiktoken downloads its BPE file on first use
        report["gpt2_comparison_skipped"] = str(e)[:120]

    # round-trip check: byte_fallback + identity normalization must be lossless
    bad = sum(sp.decode(sp.encode(d["text"])) != d["text"] for d in val_docs[:200])
    report["roundtrip_failures_first_200_val_docs"] = bad
    with open(os.path.join(args.out_dir, "tokenizer_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
