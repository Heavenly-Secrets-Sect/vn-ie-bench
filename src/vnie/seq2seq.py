"""G1: ViT5 sequence-to-sequence NER. Source: the syllables joined by spaces. Target: inline tags or a JSON list (formats.py).

The tokenizer's own normaliser is applied to the source and the target (NFKC-like: it turns a decomposed tone mark into
nothing if left alone and "…" into "..."), and the normalised tokens are stored as `tokens_aligned` so that copy
fidelity and mention alignment are judged against what the model could actually see. Characters outside the vocabulary
(en dash, curly quotes, degree sign) become <unk> and cannot be generated: that is a ceiling of the system, reported
in run_config as `oracle_f1_ceiling`.
"""
import time
import unicodedata

import torch

from .formats import format_inline, format_json, prediction_row


def normalizer_for(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    n = getattr(backend, "normalizer", None)
    if n is not None:
        return n.normalize_str
    return lambda s: unicodedata.normalize("NFC", s)


def normalised_tokens(sentence, norm):
    """Normalise each token; if that empties it or splits it, keep the original so the token count never changes."""
    out, changed = [], 0
    for t in sentence.tokens_syllable:
        n = norm(t)
        if not n.strip() or len(n.split()) != 1:
            out.append(t)
        else:
            out.append(n)
            changed += n != t
    return out, changed


def make_pair(sentence, fmt, style, norm):
    nt, changed = normalised_tokens(sentence, norm)
    spans = [(g.start, g.end, g.type) for g in sentence.gold_spans]
    target = format_inline(nt, spans, style) if fmt == "inline" else format_json(nt, spans, style)
    return {"sent": sentence, "tokens": nt, "source": " ".join(nt), "target": target, "changed": changed}


def encode_pairs(pairs, tokenizer, max_source, max_target):
    truncated = 0
    for p in pairs:
        p["src_ids"] = tokenizer(p["source"], max_length=max_source, truncation=True)["input_ids"]
        p["tgt_ids"] = tokenizer(p["target"], max_length=max_target, truncation=True)["input_ids"]
        full = tokenizer(p["target"])["input_ids"]
        truncated += len(full) > max_target
    return truncated


def collate(items, pad_id, device):
    ns, nt = max(len(i["src_ids"]) for i in items), max(len(i["tgt_ids"]) for i in items)
    src = torch.full((len(items), ns), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), ns), dtype=torch.long)
    lab = torch.full((len(items), nt), -100, dtype=torch.long)
    for k, it in enumerate(items):
        src[k, : len(it["src_ids"])] = torch.tensor(it["src_ids"])
        mask[k, : len(it["src_ids"])] = 1
        lab[k, : len(it["tgt_ids"])] = torch.tensor(it["tgt_ids"])
    return src.to(device), mask.to(device), lab.to(device)


@torch.no_grad()
def generate_rows(model, pairs, tokenizer, fmt, style, inventory, device, batch_size, max_new_tokens):
    """Greedy decoding; rows come back in the order of `pairs`."""
    model.eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i]["src_ids"]))
    rows = [None] * len(pairs)
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        chunk = [pairs[i] for i in idx]
        src, mask, _ = collate(chunk, tokenizer.pad_token_id, device)
        t0 = time.perf_counter()
        out = model.generate(input_ids=src, attention_mask=mask, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / len(chunk)
        texts = tokenizer.batch_decode(out, skip_special_tokens=True)
        for i, p, text, o in zip(idx, chunk, texts, out):
            n_out = int((o != tokenizer.pad_token_id).sum())
            rows[i] = prediction_row(p["sent"], text, fmt, inventory, style=style, aligned_tokens=p["tokens"],
                                     latency_ms=round(ms, 3), input_tokens=len(p["src_ids"]), output_tokens=n_out)
    return rows


def oracle_rows(pairs, tokenizer, fmt, style, inventory):
    """Gold targets pushed through tokenize -> decode -> parse: the ceiling the tokenizer allows."""
    rows = []
    for p in pairs:
        dec = tokenizer.decode(tokenizer(p["target"], add_special_tokens=False)["input_ids"], skip_special_tokens=True)
        rows.append(prediction_row(p["sent"], dec, fmt, inventory, style=style, aligned_tokens=p["tokens"]))
    return rows
