"""PhoNER_COVID19 loader (syllable and word CoNLL files). Data lives outside git (see data/README.md)."""
from pathlib import Path

from .align import words_match_syllables
from .schema import Sentence, Span


def read_conll(path):
    """[(tokens, tags)]; one "token tag" pair per line, blank line between sentences."""
    sents, toks, tags = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if toks:
                sents.append((toks, tags))
                toks, tags = [], []
            continue
        parts = line.rsplit(None, 1)
        toks.append(parts[0])
        tags.append(parts[1])
    if toks:
        sents.append((toks, tags))
    return sents


def bio_spans(tags):
    """BIO to [(start, end, type)], end exclusive. Returns (spans, invalid_transitions).
    An I- tag that does not continue a span of the same type starts a new span and is counted as invalid."""
    spans, invalid, cur = [], 0, None
    for i, t in enumerate(tags):
        if t == "O":
            if cur:
                spans.append(tuple(cur))
                cur = None
            continue
        prefix, _, typ = t.partition("-")
        if prefix == "B" or not cur or cur[2] != typ:
            if prefix == "I":
                invalid += 1
            if cur:
                spans.append(tuple(cur))
            cur = [i, i + 1, typ]
        else:
            cur[1] = i + 1
    if cur:
        spans.append(tuple(cur))
    return spans, invalid


def load_split(root, split):
    """root: folder with syllable/ and word/. split: train | dev | test."""
    root = Path(root)
    syl = read_conll(root / "syllable" / f"{split}_syllable.conll")
    word = read_conll(root / "word" / f"{split}_word.conll")
    out = []
    for i, (toks, tags) in enumerate(syl):
        spans, invalid = bio_spans(tags)
        tw = None
        if i < len(word) and len(word) == len(syl) and words_match_syllables(word[i][0], toks):
            tw = word[i][0]
        out.append(Sentence(id=f"phoner_{split}_{i:05d}", tokens_syllable=toks,
                            gold_spans=[Span(*s) for s in spans], tokens_word=tw,
                            meta={"invalid_bio": invalid}))
    return out
