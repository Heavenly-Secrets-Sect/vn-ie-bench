"""Rescore every returned run under a grid of scoring contracts (no GPU). Pilot, exploratory.

    python3 scripts/analysis/contract_arm.py outputs [outputs/contract_arm_pilot.json]
"""
import json
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vnie.contract import Contract  # noqa: E402
from vnie.scorer import read_jsonl, score  # noqa: E402

REF = Contract()
GRID = {
    "reference": REF,
    "word_unit": replace(REF, name="word_unit", unit="word"),
    "invalid_drop": replace(REF, name="invalid_drop", invalid="drop"),
    "copy_mentions": replace(REF, name="copy_mentions", copy_mismatch="mentions"),
    "unplaced_drop": replace(REF, name="unplaced_drop", unplaced="drop"),
    "type_agnostic": replace(REF, name="type_agnostic", type_agnostic=True),
    "unicode_none": replace(REF, name="unicode_none", unicode="none"),
    "unicode_nfd": replace(REF, name="unicode_nfd", unicode="nfd"),
    "tone_new": replace(REF, name="tone_new", tone="new"),
    "macro": replace(REF, name="macro", average="macro"),
    "lenient_all": replace(REF, name="lenient_all", invalid="drop", copy_mismatch="mentions", unplaced="drop"),
}


def main():
    root = Path(sys.argv[1])
    runs = {}
    for f in sorted(root.glob("*/seed_*/predictions.jsonl")):
        runs.setdefault(f.parts[-3], {})[int(f.parts[-2].split("_")[1])] = f
    table = {}
    for system, seeds in runs.items():
        rows = {s: read_jsonl(p) for s, p in seeds.items()}
        table[system] = {}
        for name, c in GRID.items():
            try:
                table[system][name] = {str(s): round(score(r, c)["f1"], 4) for s, r in rows.items()}
            except ValueError as e:  # e.g. word unit on runs without aligned word tokens
                table[system][name] = None
                print(f"n/a: {system} {name}: {e}", file=sys.stderr)
    names = list(GRID)
    print(f"{'system':40s} " + " ".join(f"{n[:12]:>12s}" for n in names))
    for system, t in table.items():
        print(f"{system:40s} " + " ".join((f"{st.mean(t[n].values()):12.4f}" if t[n] else f"{'n/a':>12s}") for n in names))
    if len(sys.argv) > 2:
        json.dump(table, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
