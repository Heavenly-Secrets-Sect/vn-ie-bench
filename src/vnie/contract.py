"""Scoring contract: every choice that can change a score without changing a prediction."""
from dataclasses import dataclass, asdict

import yaml


@dataclass(frozen=True)
class Contract:
    name: str = "reference"
    unit: str = "syllable"        # syllable | word (project gold and predictions onto gold word boundaries)
    unicode: str = "nfc"          # none | nfc | nfd, applied to both sides when aligning surface mentions
    tone: str = "keep"            # keep | old | new
    type_agnostic: bool = False   # ignore entity type when matching
    invalid: str = "empty"        # empty: rows that failed to parse count as no prediction; drop: exclude them
    average: str = "micro"        # micro | macro (reported F1 field "f1"; both are always computed)
    unplaced: str = "fp"          # a predicted mention that cannot be placed on the input: fp (counts as a false positive) | drop (ignored, the common convention)
    copy_mismatch: str = "invalid"  # inline rows whose copied text differs from the input: invalid (empty prediction) | mentions (align the tagged strings)

    def __post_init__(self):
        for field, allowed in (("unit", ("syllable", "word")), ("unicode", ("none", "nfc", "nfd")),
                               ("tone", ("keep", "old", "new")), ("invalid", ("empty", "drop")),
                               ("average", ("micro", "macro")), ("copy_mismatch", ("invalid", "mentions")), ("unplaced", ("fp", "drop"))):
            if getattr(self, field) not in allowed:
                raise ValueError(f"{field}={getattr(self, field)!r} not in {allowed}")

    def to_dict(self):
        return asdict(self)


def load_contract(path):
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    return Contract(**d)
