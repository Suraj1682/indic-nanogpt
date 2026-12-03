"""Exact (SHA-1 of normalized text) and fuzzy (MinHash + LSH over word 5-grams) dedup."""
from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _canon(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def exact_key(text: str) -> str:
    return hashlib.sha1(_canon(text).encode("utf-8")).hexdigest()


def minhash(text: str, num_perm: int = 128, ngram: int = 5) -> MinHash:
    words = _canon(text).split()
    m = MinHash(num_perm=num_perm)
    shingles = {" ".join(words[i:i + ngram]) for i in range(max(1, len(words) - ngram + 1))}
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


class Deduplicator:
    """Streaming dedup: call `is_duplicate(doc_id, text)` once per document in order."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 128):
        self.seen_exact: set[str] = set()
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.num_perm = num_perm
        self.exact_dups = 0
        self.fuzzy_dups = 0

    def is_duplicate(self, doc_id: str, text: str) -> bool:
        key = exact_key(text)
        if key in self.seen_exact:
            self.exact_dups += 1
            return True
        self.seen_exact.add(key)
        m = minhash(text, self.num_perm)
        if self.lsh.query(m):
            self.fuzzy_dups += 1
            return True
        self.lsh.insert(doc_id, m)
        return False
