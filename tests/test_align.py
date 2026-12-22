import pytest

from vnie.align import (align_mentions, syllables_of_words, to_syllable_span, to_word_span,
                        word_offsets, words_match_syllables)

WORDS = ["Bệnh_nhân", "được", "điều_trị", "tại", "bệnh_viện", "Đà_Nẵng", "."]
SYL = ["Bệnh", "nhân", "được", "điều", "trị", "tại", "bệnh", "viện", "Đà", "Nẵng", "."]


def test_offsets_and_match():
    assert word_offsets(WORDS) == [(0, 2), (2, 3), (3, 5), (5, 6), (6, 8), (8, 10), (10, 11)]
    assert words_match_syllables(WORDS, SYL)
    assert syllables_of_words(WORDS) == SYL
    assert not words_match_syllables(WORDS[:-1], SYL)


def test_projection_roundtrip():
    off = word_offsets(WORDS)
    assert to_word_span((8, 10), off) == (5, 6)
    assert to_syllable_span((5, 6), off) == (8, 10)
    assert to_word_span((6, 10), off) == (4, 6)


def test_projection_cuts_through_word():
    off = word_offsets(WORDS)
    assert to_word_span((1, 3), off) is None     # nhân | được cuts "Bệnh_nhân"
    assert to_word_span((9, 10), off) is None    # Nẵng alone cuts "Đà_Nẵng"


def test_align_mentions_leftmost_not_overlapping():
    toks = ["Hà", "Nội", "và", "Hà", "Nội"]
    got = align_mentions(toks, [("Hà Nội", "LOC"), ("Hà Nội", "LOC")])
    assert got == [(0, 2, "LOC"), (3, 5, "LOC")]


def test_align_mentions_not_in_input():
    got = align_mentions(["Hà", "Nội"], [("Huế", "LOC")])
    assert got == [None]


def test_align_mentions_underscore_and_unicode_form():
    import unicodedata
    toks = [unicodedata.normalize("NFD", "Đà"), "Nẵng"]
    assert align_mentions(toks, [("Đà_Nẵng", "LOC")], unicode="nfc") == [(0, 2, "LOC")]
    assert align_mentions(toks, [("Đà_Nẵng", "LOC")], unicode="none") == [None]


def test_align_mentions_tone_style():
    toks = ["Phước", "Hoà"]
    assert align_mentions(toks, [("Phước Hòa", "LOC")], tone="keep") == [None]
    assert align_mentions(toks, [("Phước Hòa", "LOC")], tone="old") == [(0, 2, "LOC")]
