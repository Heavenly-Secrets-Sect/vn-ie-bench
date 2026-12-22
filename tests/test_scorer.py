import random

import pytest
from seqeval.metrics import f1_score, precision_score, recall_score

from vnie.contract import Contract
from vnie.scorer import score

TYPES = ["PER", "LOC", "ORG"]


def rand_spans(rng, n):
    spans, i = [], 0
    while i < n:
        if rng.random() < 0.3:
            ln = rng.randint(1, 3)
            if i + ln <= n:
                spans.append((i, i + ln, rng.choice(TYPES)))
                i += ln + rng.randint(0, 1)  # sometimes adjacent spans
                continue
        i += 1
    return spans


def to_bio(spans, n):
    tags = ["O"] * n
    for s, e, t in spans:
        tags[s] = "B-" + t
        for k in range(s + 1, e):
            tags[k] = "I-" + t
    return tags


def test_matches_seqeval_on_random_data():
    rng = random.Random(0)
    rows, gold_tags, pred_tags = [], [], []
    for i in range(400):
        n = rng.randint(3, 25)
        g = rand_spans(rng, n)
        p = [s for s in g if rng.random() < 0.7] + rand_spans(rng, n)[:2]
        p = sorted(set(p))
        # keep predictions non-overlapping, as a tagger would produce
        clean, last = [], 0
        for s in p:
            if s[0] >= last:
                clean.append(s)
                last = s[1]
        rows.append({"id": i, "tokens_syllable": ["x"] * n, "gold_spans": g, "pred_spans": clean})
        gold_tags.append(to_bio(g, n))
        pred_tags.append(to_bio(clean, n))
    r = score(rows, Contract())
    assert r["micro"]["precision"] == pytest.approx(precision_score(gold_tags, pred_tags), abs=1e-9)
    assert r["micro"]["recall"] == pytest.approx(recall_score(gold_tags, pred_tags), abs=1e-9)
    assert r["micro"]["f1"] == pytest.approx(f1_score(gold_tags, pred_tags), abs=1e-9)


def test_perfect_and_empty():
    rows = [{"id": 0, "tokens_syllable": ["a", "b", "c"], "gold_spans": [[0, 2, "LOC"]], "pred_spans": [[0, 2, "LOC"]]}]
    assert score(rows, Contract())["f1"] == 1.0
    rows[0]["pred_spans"] = []
    assert score(rows, Contract())["f1"] == 0.0


def test_type_agnostic():
    rows = [{"id": 0, "tokens_syllable": ["a", "b"], "gold_spans": [[0, 2, "LOC"]], "pred_spans": [[0, 2, "ORG"]]}]
    assert score(rows, Contract())["f1"] == 0.0
    assert score(rows, Contract(type_agnostic=True))["f1"] == 1.0


def test_invalid_rows_empty_vs_drop():
    good = {"id": 0, "tokens_syllable": ["a", "b"], "gold_spans": [[0, 1, "LOC"]], "pred_spans": [[0, 1, "LOC"]]}
    bad = {"id": 1, "tokens_syllable": ["a", "b"], "gold_spans": [[0, 1, "LOC"]], "pred_spans": [[0, 1, "LOC"]], "parse_status": "json_error"}
    e = score([good, bad], Contract(invalid="empty"))
    d = score([good, bad], Contract(invalid="drop"))
    assert e["invalid_rows"] == 1 and e["micro"]["fn"] == 1 and e["f1"] == pytest.approx(2 / 3)
    assert d["dropped_rows"] == 1 and d["f1"] == 1.0


WORDS = ["Bệnh_nhân", "ở", "Đà_Nẵng"]
SYL = ["Bệnh", "nhân", "ở", "Đà", "Nẵng"]


def test_word_unit_boundary_conflicts():
    row = {"id": 0, "tokens_syllable": SYL, "tokens_word": WORDS,
           "gold_spans": [[3, 5, "LOC"], [1, 2, "PER"]], "pred_spans": [[3, 5, "LOC"], [4, 5, "LOC"]]}
    syl = score([row], Contract(unit="syllable"))
    wrd = score([row], Contract(unit="word"))
    assert syl["micro"]["tp"] == 1 and syl["boundary_conflicts"] == {"gold": 0, "pred": 0}
    assert wrd["micro"]["tp"] == 1
    assert wrd["boundary_conflicts"] == {"gold": 1, "pred": 1}
    assert wrd["micro"]["fn"] == 1 and wrd["micro"]["fp"] == 1  # the gold that cuts a word is always missed


def test_word_unit_requires_aligned_words():
    row = {"id": 0, "tokens_syllable": SYL, "gold_spans": [[3, 5, "LOC"]], "pred_spans": []}
    with pytest.raises(ValueError):
        score([row], Contract(unit="word"))


def test_mentions_aligned_under_contract():
    row = {"id": 0, "tokens_syllable": ["Phước", "Hoà", "ở", "đây"], "gold_spans": [[0, 2, "LOC"]],
           "pred_mentions": [["Phước Hòa", "LOC"], ["Huế", "LOC"]]}
    keep = score([row], Contract(tone="keep", unplaced="drop"))
    old = score([row], Contract(tone="old", unplaced="drop"))
    assert keep["micro"]["tp"] == 0 and keep["mentions_not_in_input"] == 2
    assert old["micro"]["tp"] == 1 and old["mentions_not_in_input"] == 1


def test_unplaced_mentions_count_as_false_positives_by_default():
    row = {"id": 0, "tokens_syllable": ["Hà", "Nội"], "gold_spans": [[0, 2, "LOC"]],
           "pred_mentions": [["Hà Nội", "LOC"], ["Huế", "LOC"], ["Huế", "LOC"]]}
    fp_mode = score([row], Contract())
    drop = score([row], Contract(unplaced="drop"))
    assert (fp_mode["micro"]["tp"], fp_mode["micro"]["fp"]) == (1, 1)  # the same unplaced (text, type) counts once
    assert (drop["micro"]["tp"], drop["micro"]["fp"]) == (1, 0)
    assert fp_mode["f1"] < drop["f1"]
