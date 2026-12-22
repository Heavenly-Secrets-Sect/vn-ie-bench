from pathlib import Path

import pytest

from vnie.phoner import bio_spans, load_split

ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_upload" / "phoner-covid19"


def test_bio_spans():
    assert bio_spans(["O", "B-A", "I-A", "O", "B-B"]) == ([(1, 3, "A"), (4, 5, "B")], 0)
    assert bio_spans(["I-A", "I-A"]) == ([(0, 2, "A")], 1)
    assert bio_spans(["B-A", "I-B"]) == ([(0, 1, "A"), (1, 2, "B")], 1)


@pytest.mark.skipif(not ROOT.exists(), reason="PhoNER files are not in git; see data/README.md")
def test_counts_match_audit():
    expect = {"train": (5027, 15767), "dev": (2000, 7478), "test": (3000, 11735)}
    for split, (n, ents) in expect.items():
        sents = load_split(ROOT, split)
        assert len(sents) == n
        assert sum(len(s.gold_spans) for s in sents) == ents
        assert sum(s.meta["invalid_bio"] for s in sents) == 0
