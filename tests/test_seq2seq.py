from pathlib import Path

import pytest

from vnie.contract import Contract
from vnie.phoner import load_split
from vnie.schema import Sentence, Span
from vnie.scorer import score
from vnie.seq2seq import make_pair, normalised_tokens, oracle_rows

ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_upload" / "phoner-covid19"


class CharTok:
    """Tokenizer stand-in: one id per character, decode is the inverse; characters in `lost` become <unk> and vanish on decode."""
    pad_token_id = 0

    def __init__(self, lost=""):
        self.lost, self.vocab = set(lost), {}

    def __call__(self, text, add_special_tokens=True, **kw):
        return {"input_ids": [0 if c in self.lost else self.vocab.setdefault(c, len(self.vocab) + 2) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(i, "") for i in ids)


def sent(tokens, spans):
    return Sentence("s", tokens, [Span(*s) for s in spans])


def norm(s):
    return s.replace("…", "...")


def test_normalised_tokens_keep_count_and_report_changes():
    s = sent(["Hà", "Nội", "…"], [(0, 2, "LOC")])
    toks, changed = normalised_tokens(s, norm)
    assert toks == ["Hà", "Nội", "..."] and changed == 1
    toks, _ = normalised_tokens(s, lambda t: "")  # a normaliser that empties a token must not delete it
    assert toks == ["Hà", "Nội", "…"]


def test_pair_text_and_oracle_is_perfect_when_all_characters_survive():
    s = sent(["Bệnh", "nhân", "ở", "Đà", "Nẵng", "…"], [(3, 5, "LOC")])
    p = make_pair(s, "inline", "square", norm)
    assert p["source"] == "Bệnh nhân ở Đà Nẵng ..."
    assert p["target"] == "Bệnh nhân ở [LOC] Đà Nẵng [/LOC] ..."
    rows = oracle_rows([p], CharTok(), "inline", "square", {"LOC"})
    assert score(rows, Contract())["f1"] == 1.0


def test_characters_outside_the_vocabulary_cap_the_ceiling():
    s = sent(["Hà", "Nội", "–", "Huế"], [(0, 2, "LOC"), (3, 4, "LOC")])
    p = make_pair(s, "inline", "square", norm)
    ceiling = score(oracle_rows([p], CharTok(lost="–"), "inline", "square", {"LOC"}), Contract())
    assert ceiling["f1"] == 0.0 and ceiling["invalid_rows"] == 1   # the copy no longer matches, so the row is invalid
    lenient = score(oracle_rows([p], CharTok(lost="–"), "inline", "square", {"LOC"}), Contract(copy_mismatch="mentions"))
    assert lenient["f1"] == 1.0                                       # tagged strings alone still place both entities


def test_json_pair_oracle():
    s = sent(["Hà", "Nội", "và", "Huế"], [(0, 2, "LOC"), (3, 4, "LOC")])
    p = make_pair(s, "json", "pair", norm)
    assert p["target"] == '[["Hà Nội", "LOC"], ["Huế", "LOC"]]'
    assert score(oracle_rows([p], CharTok(), "json", "pair", {"LOC"}), Contract())["f1"] == 1.0


@pytest.mark.skipif(not ROOT.exists(), reason="PhoNER files are not in git")
def test_real_vit5_tokenizer_ceiling_on_dev():
    from vnie.tagger import load_tokenizer
    from vnie.seq2seq import normalizer_for
    try:
        tok = load_tokenizer("VietAI/vit5-base")
    except Exception:
        pytest.skip("ViT5 tokenizer not available offline")
    n = normalizer_for(tok)
    dev = load_split(ROOT, "dev")
    inv = {g.type for s in dev for g in s.gold_spans}
    for fmt, style, floor in (("inline", "square", 0.99), ("json", "pair", 0.995)):
        rows = oracle_rows([make_pair(s, fmt, style, n) for s in dev], tok, fmt, style, inv)
        assert score(rows, Contract())["f1"] > floor
