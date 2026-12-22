"""Score a predictions.jsonl under one or more contracts.

    python3 scripts/score.py outputs/<run>/seed_42/predictions.jsonl configs/contracts/reference.yaml [more.yaml ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vnie.contract import load_contract  # noqa: E402
from vnie.scorer import read_jsonl, score  # noqa: E402


def main():
    rows = read_jsonl(sys.argv[1])
    for path in sys.argv[2:]:
        c = load_contract(path)
        r = score(rows, c)
        print(json.dumps({"contract": c.name, "f1": round(r["f1"], 4), "micro": {k: round(v, 4) if isinstance(v, float) else v for k, v in r["micro"].items()},
                          "invalid_rows": r["invalid_rows"], "boundary_conflicts": r["boundary_conflicts"],
                          "mentions_not_in_input": r["mentions_not_in_input"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
