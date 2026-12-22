"""Output formats for generation systems: serialisers (training targets) and parsers (model output to spans).

Two formats, both flat (no nested entities), each with two styles because some vocabularies cannot spell some characters
(ViT5 maps "<", "{" and "}" to <unk>):
  inline  style "angle" <TYPE> ... </TYPE>   or style "square" [TYPE] ... [/TYPE]
  json    style "dict" [{"text": ..., "type": ...}]   or style "pair" [["text", "type"], ...]

inline  the input tokens copied with every entity wrapped in tags, one token or tag per whitespace-separated item:
        "Bệnh nhân ở <LOCATION> Đà Nẵng </LOCATION> ."
        Spans come from position when the copied tokens equal the input; otherwise the tagged strings are kept
        as mentions and the row is marked copy_mismatch.
json    a JSON list of {"text": ..., "type": ...}; spans come from aligning the strings on the input (align.align_mentions).

parse_status is one of: ok | copy_mismatch | malformed (inline structure broken) | json_error.
Entities whose type is outside the inventory are dropped and counted in errors["unknown_type"].
"""
import json
import re
from dataclasses import dataclass, field

_TAGS = {"angle": re.compile(r"^<(/?)([^<>\s/]+)>$"), "square": re.compile(r"^\[(/?)([^\[\]\s/]+)\]$")}


@dataclass
class ParseResult:
    status: str
    spans: list = None      # [(start, end, type)] over input tokens, when positions are known
    mentions: list = None   # [(text, type)], when only strings are known
    errors: dict = field(default_factory=dict)

    def count(self, key):
        self.errors[key] = self.errors.get(key, 0) + 1


def _wrap(style, typ, closing=False):
    slash = "/" if closing else ""
    return f"<{slash}{typ}>" if style == "angle" else f"[{slash}{typ}]"


def format_inline(tokens, spans, style="angle"):
    opens, closes = {}, {}
    last = 0
    for s, e, t in sorted(spans):
        assert s >= last, "inline format is flat: overlapping spans"
        opens[s] = t
        closes[e - 1] = t
        last = e
    out = []
    for i, tok in enumerate(tokens):
        if i in opens:
            out.append(_wrap(style, opens[i]))
        out.append(tok)
        if i in closes:
            out.append(_wrap(style, closes[i], closing=True))
    return " ".join(out)


def format_json(tokens, spans, style="dict"):
    if style == "pair":
        items = [[" ".join(tokens[s:e]), t] for s, e, t in sorted(spans)]
    else:
        items = [{"text": " ".join(tokens[s:e]), "type": t} for s, e, t in sorted(spans)]
    return json.dumps(items, ensure_ascii=False)


def parse_inline(text, tokens, inventory=None, style="angle"):
    res = ParseResult("ok")
    plain, spans, mentions = [], [], []
    cur = None  # [type, first_plain_index]
    for item in text.split():
        m = _TAGS[style].match(item)
        if not m:
            plain.append(item)
            continue
        closing, typ = m.group(1) == "/", m.group(2)
        if not closing:
            if cur is not None:
                res.count("nested_or_unclosed")
                res.status = "malformed"
                cur = None
            cur = [typ, len(plain)]
        else:
            if cur is None or cur[0] != typ:
                res.count("stray_close")
                res.status = "malformed"
                cur = None
                continue
            start, end = cur[1], len(plain)
            cur = None
            if end == start:
                res.count("empty_entity")
            elif inventory is not None and typ not in inventory:
                res.count("unknown_type")
            else:
                spans.append((start, end, typ))
                mentions.append((" ".join(plain[start:end]), typ))
    if cur is not None:
        res.count("unclosed_at_end")
        res.status = "malformed"
    if res.status == "malformed":
        res.spans, res.mentions = [], []
        return res
    if plain == list(tokens):
        res.spans = spans
        res.mentions = mentions
    else:
        res.status = "copy_mismatch"
        res.spans = None
        res.mentions = mentions
    return res


def parse_json(text, inventory=None):
    res = ParseResult("ok")
    body = text.strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)  # a code fence is the only leniency
    try:
        data = json.loads(body)
    except ValueError:
        res.status = "json_error"
        res.mentions = []
        return res
    if not isinstance(data, list):
        res.status = "json_error"
        res.mentions = []
        return res
    mentions = []
    for item in data:
        if isinstance(item, list) and len(item) == 2:
            item = {"text": item[0], "type": item[1]}
        if not (isinstance(item, dict) and isinstance(item.get("text"), str) and isinstance(item.get("type"), str)) or not item["text"].strip():
            res.count("bad_item")
        elif inventory is not None and item["type"] not in inventory:
            res.count("unknown_type")
        else:
            mentions.append((item["text"], item["type"]))
    res.mentions = mentions
    return res


def prediction_row(sentence, raw_generation, fmt, inventory=None, style=None, aligned_tokens=None, **extra):
    """One predictions.jsonl line (see vnie.runio for the file layout)."""
    toks = aligned_tokens or sentence.tokens_syllable  # tokens as the model saw them (after the tokenizer's own normalisation)
    r = parse_inline(raw_generation, toks, inventory, style or "angle") if fmt == "inline" else parse_json(raw_generation, inventory)
    row = {
        "id": sentence.id,
        "tokens_syllable": toks,
        "tokens_aligned": aligned_tokens,
        "tokens_word": sentence.tokens_word,
        "gold_spans": [[s.start, s.end, s.type] for s in sentence.gold_spans],
        "pred_spans": [list(s) for s in r.spans] if r.spans is not None else None,
        "pred_mentions": [list(m) for m in r.mentions] if r.mentions is not None else None,
        "raw_generation": raw_generation,
        "parse_status": r.status,
        "parse_errors": r.errors,
    }
    row.update(extra)
    return row
