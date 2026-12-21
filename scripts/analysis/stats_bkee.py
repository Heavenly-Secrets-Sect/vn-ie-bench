"""Thong ke nhanh BKEE (processed/{train,dev,test}.json, dinh dang JSONL kieu OneIE).

Chay: python3 -I corpus/scripts/stats_bkee.py <thu_muc_processed>
In ra: so cau/van ban/event/argument moi split, phan bo event type va role,
don vi token, va ti le trigger/argument cua test da xuat hien nguyen van trong train.
"""
import json
import sys
from collections import Counter
from pathlib import Path


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm(s):
    return " ".join(s.lower().split())


def main(root):
    root = Path(root)
    data = {sp: load(root / f"{sp}.json") for sp in ("train", "dev", "test")}
    out = {}
    for sp, rows in data.items():
        docs = {r["doc_id"].rsplit("-", 1)[0] if r["doc_id"].count("-") > 1 else r["doc_id"] for r in rows}
        evs = [e for r in rows for e in r["event_mentions"]]
        args = [a for e in evs for a in e["arguments"]]
        ents = [m for r in rows for m in r["entity_mentions"]]
        rels = [m for r in rows for m in r.get("relation_mentions", [])]
        toks = [t for r in rows for t in r["tokens"]]
        multi = sum(1 for t in toks if " " in t or "_" in t)
        out[sp] = dict(
            sentences=len(rows),
            sentences_with_event=sum(1 for r in rows if r["event_mentions"]),
            doc_ids=len(docs),
            events=len(evs),
            arguments=len(args),
            entities=len(ents),
            relations=len(rels),
            tokens=len(toks),
            multi_syllable_token_share=round(multi / max(len(toks), 1), 4),
            event_types=Counter(e["event_type"] for e in evs),
            roles=Counter(a["role"] for a in args),
            trig_multi_token=sum(1 for e in evs if e["trigger"]["end"] - e["trigger"]["start"] > 1),
            trig_multi_syllable=sum(1 for e in evs if len(e["trigger"]["text"].split()) > 1),
        )

    tr_trig = {norm(e["trigger"]["text"]) for r in data["train"] for e in r["event_mentions"]}
    tr_trig_typed = {(norm(e["trigger"]["text"]), e["event_type"]) for r in data["train"] for e in r["event_mentions"]}
    tr_arg = {norm(a["text"]) for r in data["train"] for e in r["event_mentions"] for a in e["arguments"]}
    tr_arg_typed = {(norm(a["text"]), e["event_type"], a["role"]) for r in data["train"] for e in r["event_mentions"] for a in e["arguments"]}
    tr_sent = {norm(r["sentence"]) for r in data["train"]}

    print("== Kich thuoc ==")
    for sp, s in out.items():
        print(sp, {k: v for k, v in s.items() if not isinstance(v, Counter)})
    allev = sum((out[sp]["event_types"] for sp in out), Counter())
    allrole = sum((out[sp]["roles"] for sp in out), Counter())
    print("\nSo event type (tat ca split):", len(allev), "| so role:", len(allrole))
    print("Event type co trong test nhung khong co trong train:",
          sorted(set(out["test"]["event_types"]) - set(out["train"]["event_types"])))
    print("\n== Phan bo event type (train/dev/test) ==")
    for t, c in allev.most_common():
        print(f"{t}\t{out['train']['event_types'][t]}\t{out['dev']['event_types'][t]}\t{out['test']['event_types'][t]}")
    print("\n== Phan bo role (train/dev/test) ==")
    for t, c in allrole.most_common():
        print(f"{t}\t{out['train']['roles'][t]}\t{out['dev']['roles'][t]}\t{out['test']['roles'][t]}")

    for sp in ("dev", "test"):
        evs = [e for r in data[sp] for e in r["event_mentions"]]
        args = [(a, e) for e in evs for a in e["arguments"]]
        n, m = len(evs), len(args)
        print(f"\n== Chong lan {sp} voi train ==")
        print("trigger (string) da co trong train: %d/%d = %.1f%%" % (
            sum(norm(e["trigger"]["text"]) in tr_trig for e in evs), n,
            100 * sum(norm(e["trigger"]["text"]) in tr_trig for e in evs) / max(n, 1)))
        print("trigger (string, type) da co trong train: %.1f%%" % (
            100 * sum((norm(e["trigger"]["text"]), e["event_type"]) in tr_trig_typed for e in evs) / max(n, 1)))
        print("argument (string) da co trong train: %d/%d = %.1f%%" % (
            sum(norm(a["text"]) in tr_arg for a, _ in args), m,
            100 * sum(norm(a["text"]) in tr_arg for a, _ in args) / max(m, 1)))
        print("argument (string, event type, role) da co trong train: %.1f%%" % (
            100 * sum((norm(a["text"]), e["event_type"], a["role"]) in tr_arg_typed for a, e in args) / max(m, 1)))
        sents = [norm(r["sentence"]) for r in data[sp]]
        print("cau trung nguyen van voi train: %d/%d" % (sum(s in tr_sent for s in sents), len(sents)))
        print("trigger nhieu token (word-seg):", out[sp]["trig_multi_token"], "| trigger nhieu am tiet:",
              out[sp]["trig_multi_syllable"], "tren", n)


if __name__ == "__main__":
    main(sys.argv[1])
