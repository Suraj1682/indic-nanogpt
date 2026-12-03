"""Build a cleaned, deduplicated Marathi + Hindi pre-training corpus and its data card.

Sources (default): Wikipedia dumps via Hugging Face `wikimedia/wikipedia` (CC BY-SA 4.0).
Local text also works:  --local_glob "my_texts/*.txt"  (one document per file)
                   or   --local_glob "dump/*.jsonl"   (one {"text": ...} per line)

Pipeline per document:
    normalize -> PII scrub -> language ID check -> quality filters -> exact + MinHash dedup
Outputs (in --out_dir):
    train.jsonl, val.jsonl   {"text", "lang", "source"}
    data_card.json           sources, licences, per-stage drop counts, sizes

Example:
    python data/prepare.py --langs mr hi --max_docs 60000 --out_dir data/processed
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup import Deduplicator  # noqa: E402
from text_cleaning import guess_language, normalize, quality_ok, scrub_pii  # noqa: E402

WIKI_SNAPSHOT = "20231101"


def iter_wikipedia(lang: str, max_docs: int):
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", f"{WIKI_SNAPSHOT}.{lang}", split="train", streaming=True)
    for i, row in enumerate(ds):
        if i >= max_docs:
            break
        yield f"wiki-{lang}-{row['id']}", row["text"], lang, f"wikipedia/{WIKI_SNAPSHOT}.{lang}"


def iter_local(pattern: str, lang: str):
    for path in sorted(glob.glob(pattern)):
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                for j, line in enumerate(f):
                    row = json.loads(line)
                    yield f"{path}:{j}", row["text"], row.get("lang", lang), f"local:{os.path.basename(path)}"
        else:
            with open(path, encoding="utf-8") as f:
                yield path, f.read(), lang, f"local:{os.path.basename(path)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", nargs="+", default=["mr", "hi"])
    p.add_argument("--max_docs", type=int, default=60000, help="per language (Wikipedia)")
    p.add_argument("--local_glob", default=None, help="use local files instead of Wikipedia")
    p.add_argument("--local_lang", default="unk", help="declared language of local files")
    p.add_argument("--min_chars", type=int, default=200)
    p.add_argument("--dedup_threshold", type=float, default=0.8)
    p.add_argument("--val_frac", type=float, default=0.01)
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    dedup = Deduplicator(threshold=args.dedup_threshold)
    stats = defaultdict(Counter)
    pii_total = 0
    sources = set()

    if args.local_glob:
        streams = [iter_local(args.local_glob, args.local_lang)]
    else:
        streams = [iter_wikipedia(lang, args.max_docs) for lang in args.langs]

    train_f = open(os.path.join(args.out_dir, "train.jsonl"), "w", encoding="utf-8")
    val_f = open(os.path.join(args.out_dir, "val.jsonl"), "w", encoding="utf-8")
    for stream in streams:
        for doc_id, text, declared, source in stream:
            sources.add(source)
            s = stats[declared]
            s["input_docs"] += 1
            text = normalize(text)
            text, n_pii = scrub_pii(text)
            pii_total += n_pii
            lang = guess_language(text)
            if declared in ("mr", "hi") and lang in ("mr", "hi", "en") and lang != declared:
                s["drop_lang_mismatch"] += 1
                continue
            keep, reason = quality_ok(text, min_chars=args.min_chars)
            if not keep:
                s[f"drop_{reason}"] += 1
                continue
            if dedup.is_duplicate(doc_id, text):
                s["drop_duplicate"] += 1
                continue
            s["kept_docs"] += 1
            s["kept_chars"] += len(text)
            out = val_f if rng.random() < args.val_frac else train_f
            out.write(json.dumps({"text": text, "lang": declared, "source": source}, ensure_ascii=False) + "\n")
    train_f.close()
    val_f.close()

    card = {
        "name": "indic-nanogpt pre-training corpus",
        "languages": args.langs if not args.local_glob else [args.local_lang],
        "sources": sorted(sources),
        "licence": "Wikipedia text: CC BY-SA 4.0 (attribution + share-alike apply to redistributed data)",
        "pipeline": ["unicode NFC + whitespace normalization", "PII scrubbing (email, phone, Aadhaar-like, URL)",
                     "script/function-word language ID", "quality heuristics (length, symbol ratio, repeated lines)",
                     f"exact SHA-1 + MinHash-LSH dedup (word 5-grams, Jaccard>={args.dedup_threshold})"],
        "pii_replacements": pii_total,
        "exact_duplicates": dedup.exact_dups,
        "fuzzy_duplicates": dedup.fuzzy_dups,
        "per_language": {k: dict(v) for k, v in stats.items()},
        "val_fraction": args.val_frac,
        "seed": args.seed,
    }
    with open(os.path.join(args.out_dir, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print(json.dumps(card["per_language"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
