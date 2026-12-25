"""VietMed-NER loader (Le-Duc et al., NAACL 2025 Industry): transcripts of medical speech, syllables only, 18 types.

The release is parquet with audio. scripts/prepare_vietmed.py keeps the text columns and writes one JSON line per
sentence, {"words": [...], "labels": [...]}, to <root>/{train,dev,test}.jsonl; labels are kept exactly as released.
The released outside label is the digit "0", not the letter "O". Stray I- tags (16 train, 7 test) open a new span,
the same rule as for PhoNER. The type name DISEASESYMTOM is spelled as released.
"""
import json
from pathlib import Path

from .phoner import bio_spans
from .schema import Sentence, Span


def load_split(root, split):
    """split: train | dev | test. There is no word segmentation, so tokens_word is always None."""
    out = []
    with open(Path(root) / f"{split}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if len(r["words"]) != len(r["labels"]):
                raise ValueError(f"{split} line {i}: {len(r['words'])} words, {len(r['labels'])} labels")
            spans, invalid = bio_spans(["O" if t == "0" else t for t in r["labels"]])
            out.append(Sentence(id=f"vietmed_{split}_{i:05d}", tokens_syllable=r["words"], gold_spans=[Span(*s) for s in spans],
                                meta={"invalid_bio": invalid}))
    return out
