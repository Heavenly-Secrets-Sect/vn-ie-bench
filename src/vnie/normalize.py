"""Unicode form and tone-mark placement, applied to both sides before comparing strings.

Vietnamese has two conventions for the tone mark on an open syllable ending in oa, oe or uy:
old style puts it on the second vowel (hoà, khoẻ, thuỷ), new style on the first (hòa, khỏe, thủy).
With a final consonant the tone is on the second vowel in both styles (toán), so nothing changes.
"""
import re
import unicodedata

_TONES = {"̀", "́", "̉", "̃", "̣"}
_PAIRS = {("o", "a"), ("o", "e"), ("u", "y")}
_RUN = re.compile(r"[^\W\d_]+")


def unicode_form(text, form):
    if form == "none":
        return text
    if form in ("nfc", "nfd"):
        return unicodedata.normalize(form.upper(), text)
    raise ValueError(f"unknown unicode form: {form}")


def _tone_run(run, style):
    entries = []  # [chars, tone]
    for ch in unicodedata.normalize("NFD", run):
        if unicodedata.combining(ch) and entries:
            if ch in _TONES:
                entries[-1][1] = ch
            else:
                entries[-1][0] += ch
        else:
            entries.append([ch, None])
    if len(entries) >= 2:
        a, b = entries[-2][0][0].lower(), entries[-1][0][0].lower()
        qu = len(entries) >= 3 and entries[-3][0][0].lower() == "q"
        if (a, b) in _PAIRS and not (a == "u" and qu):
            tone = entries[-2][1] or entries[-1][1]
            if tone:
                entries[-2][1] = tone if style == "new" else None
                entries[-1][1] = tone if style == "old" else None
    out = "".join(c + (t or "") for c, t in entries)
    return unicodedata.normalize("NFC", out)


def tone_style(text, style):
    """style: keep | old | new"""
    if style == "keep":
        return text
    if style not in ("old", "new"):
        raise ValueError(f"unknown tone style: {style}")
    return _RUN.sub(lambda m: _tone_run(m.group(0), style), text)


def normalize(text, unicode="none", tone="keep"):
    """Tone placement first (it returns NFC), then the requested Unicode form.
    With unicode="none" and a tone change the result is NFC."""
    if tone != "keep":
        text = tone_style(text, tone)
    return unicode_form(text, unicode)
