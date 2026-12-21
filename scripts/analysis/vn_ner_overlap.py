"""Đo chồng lấn entity train/test và lệch ranh giới word/syllable cho dataset NER tiếng Việt.

Chạy: python3 -I vn_ner_overlap.py <format> <train> <test> [--name NAME]
  format: phoner-json (JSON lines {"words","tags"}) | parquet (cột words, labels)
Tùy chọn boundary: python3 -I vn_ner_overlap.py boundary <syllable.json> <word.json>
Dữ liệu tải về là untrusted: chỉ đọc JSON/parquet, không exec gì từ đó.
"""
import json
import sys
from collections import Counter


def load(fmt, path):
    sents = []
    if fmt == "phoner-json":
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    sents.append((d["words"], d["tags"]))
    elif fmt == "parquet":
        import pyarrow.parquet as pq
        t = pq.read_table(path, columns=["words", "labels"]).to_pylist()
        sents = [(r["words"], r["labels"]) for r in t]
    elif fmt == "wikiann":
        import pyarrow.parquet as pq
        names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        t = pq.read_table(path, columns=["tokens", "ner_tags"]).to_pylist()
        sents = [(r["tokens"], [names[i] for i in r["ner_tags"]]) for r in t]
    elif fmt == "seqio":  # thư mục có seq.in / seq.out (PhoATIS)
        with open(path + "/seq.in", encoding="utf-8") as f1, open(path + "/seq.out", encoding="utf-8") as f2:
            for a, b in zip(f1, f2):
                sents.append((a.split(), b.split()))
    else:
        raise SystemExit("format lạ: " + fmt)
    return sents


def spans(tags):
    """BIO -> list (start, end_exclusive, type). I- không có B- trước thì coi là mở span mới."""
    out, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[2] != t[2:])):
            if cur:
                out.append((cur[0], i, cur[2]))
            cur = [i, None, t[2:]]
        elif t.startswith("I-"):
            continue
        else:
            if cur:
                out.append((cur[0], i, cur[2]))
            cur = None
    return out


def norm(words):
    # bỏ dấu gạch dưới của word segmentation để so trên chuỗi syllable
    return " ".join(w.replace("_", " ") for w in words)


def mentions(sents):
    m = []
    for words, tags in sents:
        for s, e, ty in spans(tags):
            m.append((norm(words[s:e]), ty))
    return m


def overlap(fmt, train, test, name):
    tr, te = mentions(load(fmt, train)), mentions(load(fmt, test))
    tr_s = {s for s, _ in tr}
    tr_sl = {s.lower() for s, _ in tr}
    tr_st = set(tr)
    types_by_surface = {}
    for s, ty in tr:
        types_by_surface.setdefault(s, set()).add(ty)
    n = len(te)
    seen_s = sum(s in tr_s for s, _ in te)
    seen_sl = sum(s.lower() in tr_sl for s, _ in te)
    seen_st = sum((s, t) in tr_st for s, t in te)
    seen_diff = sum(s in tr_s and (s, t) not in tr_st for s, t in te)
    uniq = set(te)
    u_seen_st = sum(x in tr_st for x in uniq)
    print(f"## {name}")
    print(f"train mentions={len(tr)} test mentions={n} test unique (surface,type)={len(uniq)}")
    print(f"test mention có surface đã thấy trong train: {seen_s} ({100*seen_s/n:.1f}%)")
    print(f"  (không phân biệt hoa thường: {seen_sl} ({100*seen_sl/n:.1f}%))")
    print(f"test mention có cặp surface+type đã thấy: {seen_st} ({100*seen_st/n:.1f}%)")
    print(f"test mention surface đã thấy nhưng chỉ với type khác: {seen_diff} ({100*seen_diff/n:.1f}%)")
    print(f"unique (surface,type) test đã thấy: {u_seen_st}/{len(uniq)} ({100*u_seen_st/len(uniq):.1f}%)")
    per = Counter(t for _, t in te)
    per_seen = Counter(t for s, t in te if (s, t) in tr_st)
    print("theo type (seen surface+type / tổng):")
    for t, c in per.most_common():
        print(f"  {t}: {per_seen[t]}/{c} ({100*per_seen[t]/c:.1f}%)")
    amb = sum(1 for s, ts in types_by_surface.items() if len(ts) > 1)
    print(f"surface trong train mang >1 type: {amb}/{len(types_by_surface)}")


def boundary(syl_path, word_path, fmt="phoner-json"):
    import unicodedata
    syl, wrd = load(fmt, syl_path), load(fmt, word_path)
    assert len(syl) == len(wrd), (len(syl), len(wrd))
    mism_sent = cut = total = 0
    text_diff = 0
    w2s_mismatch = w2s_total = 0
    for (sw, st), (ww, wt) in zip(syl, wrd):
        # map word index -> khoảng syllable
        bounds, pos = [], 0
        for w in ww:
            k = len(w.split("_")) if w != "_" else 1
            bounds.append((pos, pos + k))
            pos += k
        if pos != len(sw):
            mism_sent += 1
            continue
        nf = lambda x: unicodedata.normalize("NFC", x)
        if [nf(x) for x in norm(ww).split(" ")] != [nf(x) for x in sw]:
            text_diff += 1  # cùng số syllable nhưng khác chữ (ví dụ vị trí dấu thanh)
        starts = {b[0] for b in bounds}
        ends = {b[1] for b in bounds}
        sspans = spans(st)
        for s, e, ty in sspans:
            total += 1
            if s not in starts or e not in ends:
                cut += 1
        # chiếu span word-level sang syllable, so với gold syllable
        sset = set(sspans)
        for s, e, ty in spans(wt):
            w2s_total += 1
            if (bounds[s][0], bounds[e - 1][1], ty) not in sset:
                w2s_mismatch += 1
    print(f"câu không căn được giữa hai bản (khác số syllable): {mism_sent}/{len(syl)}")
    print(f"câu căn được nhưng khác chữ (ví dụ kiểu bỏ dấu hoà/hòa): {text_diff}/{len(syl)}")
    print(f"entity syllable-level cắt ngang ranh giới word: {cut}/{total} ({100*cut/max(total,1):.2f}%)")
    print(f"entity word-level chiếu sang syllable không khớp gold syllable: {w2s_mismatch}/{w2s_total} ({100*w2s_mismatch/max(w2s_total,1):.2f}%)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "boundary":
        boundary(a[1], a[2], a[3] if len(a) > 3 else "phoner-json")
    else:
        name = a[a.index("--name") + 1] if "--name" in a else a[2]
        overlap(a[0], a[1], a[2], name)
