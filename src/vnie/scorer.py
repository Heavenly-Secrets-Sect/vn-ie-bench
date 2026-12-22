"""Scorer. Reads prediction rows and a Contract; knows nothing about how the predictions were made.

A row has: id, tokens_syllable, gold_spans [[s, e, type]], and either pred_spans [[s, e, type]] or
pred_mentions [[text, type]] (aligned with align.align_mentions under the contract), plus optional
tokens_word and parse_status ("ok" by default).

Strict match = same (start, end, type) in the contract's unit. Spans that cut through a word cannot be
expressed in word units: a gold span like that is a false negative for every system, a predicted one is a
false positive; both are counted in "boundary_conflicts".
"""
import json
from collections import Counter

from .align import align_mentions, to_word_span, word_offsets, words_match_syllables


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _spans(row, contract):
    gold = [tuple(s) for s in row["gold_spans"]]
    status = row.get("parse_status", "ok")
    unplaced = []
    usable = status == "ok" or (status == "copy_mismatch" and contract.copy_mismatch == "mentions")
    if not usable:
        pred = []
    elif row.get("pred_spans") is not None:
        pred = [tuple(s) for s in row["pred_spans"]]
    else:
        placed = align_mentions(row.get("tokens_aligned") or row["tokens_syllable"], [tuple(m) for m in row.get("pred_mentions", [])],
                                contract.unicode, contract.tone)
        mentions = [tuple(m) for m in row.get("pred_mentions", [])]
        unplaced = sorted({m for m, p in zip(mentions, placed) if p is None})  # distinct (text, type)
        pred = [p for p in placed if p is not None]
    return gold, pred, ("ok" if usable else status), unplaced


def _to_unit(spans, row, contract):
    """Returns (spans in the contract's unit, number that cannot be expressed)."""
    if contract.unit == "syllable":
        return list(spans), 0
    tw = row.get("tokens_word")
    if not tw or not words_match_syllables(tw, row["tokens_syllable"]):
        raise ValueError(f"row {row.get('id')}: word unit needs tokens_word aligned with tokens_syllable")
    off = word_offsets(tw)
    out, bad = [], 0
    for s, e, t in spans:
        w = to_word_span((s, e), off)
        if w is None:
            bad += 1
        else:
            out.append((w[0], w[1], t))
    return out, bad


def score(rows, contract):
    tp, fp, fn = Counter(), Counter(), Counter()
    conflicts_gold = conflicts_pred = not_in_input = invalid_rows = dropped = 0
    for row in rows:
        gold, pred, status, unplaced = _spans(row, contract)
        if status != "ok":
            invalid_rows += 1
            if contract.invalid == "drop":
                dropped += 1
                continue
        not_in_input += len(unplaced)
        if contract.unplaced == "fp":
            for _, typ in unplaced:
                fp[typ] += 1
        g, bg = _to_unit(gold, row, contract)
        p, bp = _to_unit(pred, row, contract)
        conflicts_gold += bg
        conflicts_pred += bp
        key = (lambda s: (s[0], s[1])) if contract.type_agnostic else (lambda s: s)
        gset, pset = {key(s): s for s in g}, {key(s): s for s in p}
        for k, s in gset.items():
            (tp if k in pset else fn)[s[2]] += 1
        for k, s in pset.items():
            if k not in gset:
                fp[s[2]] += 1
        if bg:  # gold spans that cut a word cannot be matched by any system in word units
            fn["<boundary_conflict>"] += bg
        if bp:
            fp["<boundary_conflict>"] += bp
    types = sorted(set(tp) | set(fp) | set(fn))
    per_type = {}
    for t in types:
        per_type[t] = _prf(tp[t], fp[t], fn[t])
    T, P_, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro = _prf(T, P_, N)
    real = [t for t in types if t != "<boundary_conflict>"]
    macro_f1 = sum(per_type[t]["f1"] for t in real) / len(real) if real else 0.0
    return {
        "contract": contract.to_dict(),
        "n_rows": len(rows), "invalid_rows": invalid_rows, "dropped_rows": dropped,
        "mentions_not_in_input": not_in_input,
        "boundary_conflicts": {"gold": conflicts_gold, "pred": conflicts_pred},
        "micro": micro, "macro_f1": macro_f1,
        "f1": micro["f1"] if contract.average == "micro" else macro_f1,
        "per_type": per_type,
    }


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}
