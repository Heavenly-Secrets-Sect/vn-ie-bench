import json
from pathlib import Path

import pytest

from vnie.formats import format_inline, format_json, prediction_row
from vnie.contract import Contract
from vnie.scorer import score
from vnie.vietmed import load_split

ROOT = Path(__file__).resolve().parents[1] / "data" / "vietmed-ner"


def test_zero_is_outside_and_stray_i_opens_a_span(tmp_path):
    rows = [{"words": ["ba", "má", "bị", "béo", "phì"], "labels": ["B-GENDER", "B-GENDER", "0", "B-DISEASESYMTOM", "I-DISEASESYMTOM"]},
            {"words": ["a", "b"], "labels": ["0", "I-AGE"]}]
    (tmp_path / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    a, b = load_split(tmp_path, "dev")
    assert [(s.start, s.end, s.type) for s in a.gold_spans] == [(0, 1, "GENDER"), (1, 2, "GENDER"), (3, 5, "DISEASESYMTOM")]
    assert [(s.start, s.end, s.type) for s in b.gold_spans] == [(1, 2, "AGE")] and b.meta["invalid_bio"] == 1
    assert a.id == "vietmed_dev_00000" and a.tokens_word is None


def test_length_mismatch_is_an_error(tmp_path):
    (tmp_path / "dev.jsonl").write_text(json.dumps({"words": ["a"], "labels": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split(tmp_path, "dev")


@pytest.mark.skipif(not ROOT.exists(), reason="VietMed-NER not on this machine")
def test_counts_and_gold_roundtrip():
    want = {"train": (4616, 11747, 16), "dev": (1154, 2889, 0), "test": (3497, 8338, 7)}
    for split, (n, m, bad) in want.items():
        sents = load_split(ROOT, split)
        assert (len(sents), sum(len(s.gold_spans) for s in sents), sum(s.meta["invalid_bio"] for s in sents)) == (n, m, bad)
        for fmt, style, ser in (("inline", "square", format_inline), ("json", "pair", format_json)):
            rows = [prediction_row(s, ser(s.tokens_syllable, [(g.start, g.end, g.type) for g in s.gold_spans], style), fmt, style=style) for s in sents]
            f1 = score(rows, Contract())["f1"]
            print(split, fmt, f1)
            assert f1 == 1.0 if fmt == "inline" else f1 > 0.99
