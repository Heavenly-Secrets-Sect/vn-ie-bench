import unicodedata

from vnie.normalize import normalize, tone_style, unicode_form


def test_old_style_to_new():
    assert tone_style("hoà", "new") == "hòa"
    assert tone_style("Thuỷ", "new") == "Thủy"
    assert tone_style("khoẻ", "new") == "khỏe"
    assert tone_style("Phước_Hoà", "new") == "Phước_Hòa"


def test_new_style_to_old():
    assert tone_style("hòa", "old") == "hoà"
    assert tone_style("thủy", "old") == "thuỷ"
    assert tone_style("khỏe", "old") == "khoẻ"


def test_closed_syllables_and_other_vowels_unchanged():
    for w in ("toán", "hoàn", "thuế", "quý", "quỳnh", "gia", "đà", "Nẵng", "hoặc", "thuở"):
        assert tone_style(w, "new") == w
        assert tone_style(w, "old") == w


def test_qu_is_onset():
    assert tone_style("quý", "old") == "quý"  # u after q is not a vowel nucleus
    assert tone_style("quỳ", "new") == "quỳ"


def test_idempotent_and_keep():
    for w in ("hoà", "hòa", "thuỷ", "thủy"):
        assert tone_style(tone_style(w, "new"), "new") == tone_style(w, "new")
        assert tone_style(w, "keep") == w


def test_unicode_forms():
    nfd = unicodedata.normalize("NFD", "Hà Nội")
    assert nfd != "Hà Nội"
    assert unicode_form(nfd, "nfc") == "Hà Nội"
    assert unicode_form("Hà Nội", "nfd") == nfd
    assert unicode_form(nfd, "none") == nfd


def test_normalize_composes_tone_then_form():
    assert normalize("hoà", "nfc", "new") == "hòa"
    assert unicodedata.normalize("NFC", normalize("hoà", "nfd", "new")) == "hòa"
