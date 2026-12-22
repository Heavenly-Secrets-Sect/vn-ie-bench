"""Deterministic alignment between syllables, words and surface strings.

A word token joins its syllables with "_" (PhoNER word files, RDRSegmenter). All spans are over syllable
tokens, end exclusive, unless a function says otherwise.
"""
from .normalize import normalize


def word_offsets(tokens_word):
    """[(first_syllable, end_syllable)] for every word token."""
    out, pos = [], 0
    for w in tokens_word:
        n = len([s for s in w.split("_") if s]) or 1
        out.append((pos, pos + n))
        pos += n
    return out


def syllables_of_words(tokens_word):
    return [s for w in tokens_word for s in (w.split("_") if w.strip("_") else [w])]


def words_match_syllables(tokens_word, tokens_syllable):
    return syllables_of_words(tokens_word) == list(tokens_syllable)


def to_word_span(span, offsets):
    """Project a syllable span to word indices; None when it cuts through a word."""
    s, e = span[0], span[1]
    starts = {a: i for i, (a, _) in enumerate(offsets)}
    ends = {b: i + 1 for i, (_, b) in enumerate(offsets)}
    if s in starts and e in ends:
        return (starts[s], ends[e])
    return None


def to_syllable_span(span, offsets):
    """Inverse of to_word_span (word indices to syllable indices)."""
    return (offsets[span[0]][0], offsets[span[1] - 1][1])


def _syllables(text, unicode, tone):
    return [s for s in normalize(text, unicode, tone).replace("_", " ").split() if s]


def align_mentions(tokens_syllable, mentions, unicode="nfc", tone="keep"):
    """Place surface mentions on the input. Rule (deterministic, documented in the paper):
    mentions are processed in the given order; each takes the leftmost occurrence whose syllables
    (after normalisation on both sides) match and that does not overlap an earlier mention.
    Returns [(start, end, type) or None for a mention that is not in the input]."""
    toks = [normalize(t, unicode, tone) for t in tokens_syllable]
    used = []
    out = []
    for text, typ in mentions:
        target = _syllables(text, unicode, tone)
        found = None
        if target:
            n = len(target)
            for i in range(len(toks) - n + 1):
                if toks[i:i + n] == target and not any(i < e and s < i + n for s, e in used):
                    found = (i, i + n)
                    break
        if found:
            used.append(found)
            out.append((found[0], found[1], typ))
        else:
            out.append(None)
    return out
