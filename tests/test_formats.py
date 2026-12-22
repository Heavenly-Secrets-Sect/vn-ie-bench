from pathlib import Path

import pytest

from vnie.contract import Contract
from vnie.formats import format_inline, format_json, parse_inline, parse_json, prediction_row
from vnie.phoner import load_split
from vnie.schema import Sentence, Span
from vnie.scorer import score

TOKS = ["Bệnh", "nhân", "ở", "Đà", "Nẵng", "và", "Hà", "Nội", "."]
SPANS = [(3, 5, "LOCATION"), (6, 8, "LOCATION")]
INV = {"LOCATION", "NAME"}
ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_upload" / "phoner-covid19"


def test_inline_roundtrip():
    text = format_inline(TOKS, SPANS)
    assert text == "Bệnh nhân ở <LOCATION> Đà Nẵng </LOCATION> và <LOCATION> Hà Nội </LOCATION> ."
    r = parse_inline(text, TOKS, INV)
    assert r.status == "ok" and r.spans == SPANS and r.errors == {}


def test_inline_copy_mismatch_keeps_mentions():
    r = parse_inline("Bệnh nhân ở <LOCATION> Đà Nẵng </LOCATION> và Hà Nội", TOKS, INV)
    assert r.status == "copy_mismatch" and r.spans is None and r.mentions == [("Đà Nẵng", "LOCATION")]


@pytest.mark.parametrize("bad", ["<LOCATION> Đà Nẵng", "Đà Nẵng </LOCATION>", "<LOCATION> a <NAME> b </NAME> </LOCATION>"])
def test_inline_malformed(bad):
    r = parse_inline(bad, TOKS, INV)
    assert r.status == "malformed" and r.spans == [] and r.errors


def test_inline_unknown_type_dropped_and_counted():
    r = parse_inline("Bệnh nhân ở <CITY> Đà Nẵng </CITY> và Hà Nội .".replace("và Hà Nội .", "và Hà Nội ."), TOKS, INV)
    assert r.errors.get("unknown_type") == 1 and r.mentions == []


def test_json_roundtrip_and_errors():
    text = format_json(TOKS, SPANS)
    r = parse_json(text, INV)
    assert r.status == "ok" and r.mentions == [("Đà Nẵng", "LOCATION"), ("Hà Nội", "LOCATION")]
    assert parse_json("[]", INV).mentions == []
    assert parse_json("not json", INV).status == "json_error"
    assert parse_json('{"a": 1}', INV).status == "json_error"
    r = parse_json('```json\n[{"text": "Đà Nẵng", "type": "CITY"}, {"text": 3}, {"text": "Hà Nội", "type": "LOCATION"}]\n```', INV)
    assert r.mentions == [("Hà Nội", "LOCATION")] and r.errors == {"unknown_type": 1, "bad_item": 1}


def sent(spans=SPANS, toks=TOKS):
    return Sentence("s0", toks, [Span(*s) for s in spans])


def test_prediction_row_scores_through_scorer():
    s = sent()
    for fmt, text in (("inline", format_inline(TOKS, SPANS)), ("json", format_json(TOKS, SPANS))):
        row = prediction_row(s, text, fmt, INV)
        assert row["parse_status"] == "ok"
        assert score([row], Contract())["f1"] == 1.0


def test_copy_mismatch_knob():
    s = sent()
    row = prediction_row(s, "Bệnh nhân ở <LOCATION> Đà Nẵng </LOCATION> và Hà Nội", "inline", INV)
    assert score([row], Contract(copy_mismatch="invalid"))["micro"]["tp"] == 0
    assert score([row], Contract(copy_mismatch="mentions"))["micro"]["tp"] == 1


@pytest.mark.skipif(not ROOT.exists(), reason="PhoNER files are not in git; see data/README.md")
def test_phoner_gold_roundtrip_all_splits():
    """The parser must give 100% F1 on gold targets before any GPU time is spent. Inline is exact; JSON is
    limited by strings that occur twice in a sentence with only one occurrence annotated."""
    inv = set()
    for split in ("train", "dev", "test"):
        for s in load_split(ROOT, split):
            inv |= {g.type for g in s.gold_spans}
    for split in ("train", "dev", "test"):
        sents = load_split(ROOT, split)
        for fmt, make in (("inline", format_inline), ("json", format_json)):
            rows = [prediction_row(s, make(s.tokens_syllable, [(g.start, g.end, g.type) for g in s.gold_spans]), fmt, inv) for s in sents]
            assert all(r["parse_status"] == "ok" for r in rows)
            f1 = score(rows, Contract())["f1"]
            if fmt == "inline":
                assert f1 == 1.0, (split, f1)
            else:
                assert f1 > 0.99, (split, f1)


def test_square_inline_and_pair_json_roundtrip():
    text = format_inline(TOKS, SPANS, style="square")
    assert text == "Bệnh nhân ở [LOCATION] Đà Nẵng [/LOCATION] và [LOCATION] Hà Nội [/LOCATION] ."
    r = parse_inline(text, TOKS, INV, style="square")
    assert r.status == "ok" and r.spans == SPANS
    assert parse_inline(text, TOKS, INV).spans in ([], None)  # the angle parser does not read square tags
    pairs = format_json(TOKS, SPANS, style="pair")
    assert pairs == '[["Đà Nẵng", "LOCATION"], ["Hà Nội", "LOCATION"]]'
    assert parse_json(pairs, INV).mentions == [("Đà Nẵng", "LOCATION"), ("Hà Nội", "LOCATION")]


def test_prediction_row_style():
    s = sent()
    row = prediction_row(s, format_inline(TOKS, SPANS, style="square"), "inline", INV, style="square")
    assert row["parse_status"] == "ok" and score([row], Contract())["f1"] == 1.0
    row = prediction_row(s, format_json(TOKS, SPANS, style="pair"), "json", INV, style="pair")
    assert score([row], Contract())["f1"] == 1.0
