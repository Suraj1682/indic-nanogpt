import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

from dedup import Deduplicator  # noqa: E402
from model import GPT, GPTConfig, apply_rope, rope_cache  # noqa: E402
from text_cleaning import guess_language, normalize, quality_ok, scrub_pii  # noqa: E402


def test_normalize_unifies_nukta_forms():
    # precomposed qa (U+0958) and ka + nukta (U+0915 U+093C) must map to one canonical form
    assert normalize(chr(0x0958)) == normalize(chr(0x0915) + chr(0x093C))


def test_pii_scrubbed():
    text, n = scrub_pii("मेल a.b@example.com फोन +91 9876543210")
    assert "<EMAIL>" in text and "<PHONE>" in text and n == 2


def test_language_id():
    assert guess_language("पुणे हे महाराष्ट्रातील शहर आहे आणि येथे शाळा आहेत.") == "mr"
    assert guess_language("दिल्ली भारत की राजधानी है और यहाँ कई इमारतें हैं।") == "hi"
    assert guess_language("This sentence is entirely English text.") == "en"


def test_quality_filters():
    assert quality_ok("!!!! ##### " * 40)[1] == "symbol_heavy"
    assert quality_ok("छोटा")[1] == "too_short"


def test_dedup_exact_and_fuzzy():
    d = Deduplicator(threshold=0.7)
    base = " ".join(f"शब्द{i}" for i in range(200))
    assert not d.is_duplicate("a", base)
    assert d.is_duplicate("b", base)                      # exact
    assert d.is_duplicate("c", base + " अतिरिक्त")          # near-duplicate
    assert not d.is_duplicate("d", " ".join(f"नवीन{i}" for i in range(200)))


def test_rope_preserves_norm():
    cos, sin = rope_cache(16, 8, 10000.0)
    x = torch.randn(1, 2, 16, 8)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_causal_mask():
    """Changing a future token must not change logits at earlier positions."""
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_kv_head=2, d_model=32)).eval()
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % 50
    la, _ = m(x, x)
    lb, _ = m(y, y)
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-5)
    assert not torch.allclose(la[0, -1], lb[0, -1])


def test_overfit_single_batch():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=30, block_size=8, n_layer=1, n_head=2, n_kv_head=1, d_model=32))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randint(0, 30, (4, 8))
    for _ in range(150):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
