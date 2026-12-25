"""Token-classification systems on one shared recipe: CR (PhoBERT, XLM-R) and C6 (ViT5 encoder).

Every system is encoder + dropout + one linear layer over the first subword of each word, so the only things that
change between systems are the checkpoint and the input unit (words joined by "_" for PhoBERT, syllables otherwise).
Predictions are projected back to syllable spans and scored with vnie.scorer under the reference contract.
"""
import random
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .align import to_syllable_span, to_word_span, word_offsets
from .crf import CRF, bio_constraints, pack_words, viterbi
from .phoner import bio_spans


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_inventory(sentences):
    types = sorted({g.type for s in sentences for g in s.gold_spans})
    labels = ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]
    return labels, types


def units(sentence, unit):
    """Returns (tokens fed to the model, offsets of each token in syllables)."""
    if unit == "word":
        if sentence.tokens_word is None:
            raise ValueError(f"{sentence.id}: word unit needs tokens_word")
        return sentence.tokens_word, word_offsets(sentence.tokens_word)
    return sentence.tokens_syllable, [(i, i + 1) for i in range(len(sentence.tokens_syllable))]


def unit_tags(sentence, unit, offsets):
    """BIO tags per model token. A gold span that cuts through a word is snapped outward to whole words for training."""
    tags = ["O"] * len(offsets)
    for g in sentence.gold_spans:
        if unit == "syllable":
            lo, hi = g.start, g.end
        else:
            lo = next(i for i, (a, b) in enumerate(offsets) if a <= g.start < b)
            hi = next(i for i, (a, b) in enumerate(offsets) if a < g.end <= b) + 1
        tags[lo] = f"B-{g.type}"
        for k in range(lo + 1, hi):
            tags[k] = f"I-{g.type}"
    return tags


@dataclass
class Encoded:
    input_ids: list
    first_positions: list   # position of each word's first subword in input_ids; None if truncated
    n_subwords: int


def special_layout(tokenizer):
    """(prefix ids, suffix ids) the tokenizer wraps around a sequence, found by probing so it works across transformers versions."""
    plain = tokenizer("a", add_special_tokens=False)["input_ids"]
    full = tokenizer("a", add_special_tokens=True)["input_ids"]
    for i in range(len(full) - len(plain) + 1):
        if full[i:i + len(plain)] == plain:
            return full[:i], full[i + len(plain):]
    raise ValueError("cannot locate the special tokens around the probe sequence")


def encode(tokenizer, words, max_len):
    prefix, suffix = special_layout(tokenizer)
    flat, first = [], []
    for w in words:
        pieces = tokenizer.tokenize(w) or [tokenizer.unk_token]
        first.append(len(flat))
        flat.extend(tokenizer.convert_tokens_to_ids(pieces))
    flat = flat[: max_len - len(prefix) - len(suffix)]
    ids = prefix + flat + suffix
    pos = [(f + len(prefix)) if f < len(flat) else None for f in first]
    return Encoded(ids, pos, len(ids))


class Tagger(nn.Module):
    """decode: argmax (each word on its own) | viterbi (best valid BIO sequence of the softmax tagger) | crf. The last two need `labels`."""

    def __init__(self, encoder, hidden, n_labels, dropout=0.1, decode="argmax", labels=None):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_labels)
        self.decode = decode
        self.crf = CRF(labels) if decode == "crf" else None
        self.constraints = bio_constraints(labels) if decode == "viterbi" else None

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.drop(h))


def load_tokenizer(model_path):
    """AutoTokenizer, with a fallback for checkpoints whose tokenizer.json transformers 5 cannot parse (ViT5):
    load tokenizer.json directly through the tokenizers library. Not the slow T5Tokenizer: with this checkpoint it
    splits "▁" from the word and gives different pieces."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        return AutoTokenizer.from_pretrained(model_path)
    except TypeError:
        p = Path(model_path) / "tokenizer.json"
        if not p.exists():
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(model_path, "tokenizer.json")
        return PreTrainedTokenizerFast(tokenizer_file=str(p), unk_token="<unk>", eos_token="</s>", pad_token="<pad>")


def load_encoder(model_path, arch):
    from transformers import AutoModel, T5EncoderModel
    enc = T5EncoderModel.from_pretrained(model_path) if arch == "t5" else AutoModel.from_pretrained(model_path)
    return enc, enc.config.d_model if arch == "t5" else enc.config.hidden_size


def make_batch(items, pad_id, device):
    n = max(len(i["ids"]) for i in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    labels = torch.full((len(items), n), -100, dtype=torch.long)
    for k, it in enumerate(items):
        L = len(it["ids"])
        ids[k, :L] = torch.tensor(it["ids"])
        mask[k, :L] = 1
        for p, y in zip(it["pos"], it["y"]):
            if p is not None and y is not None:
                labels[k, p] = y
    return ids.to(device), mask.to(device), labels.to(device)


def prepare(sentences, tokenizer, unit, label2id, max_len):
    items = []
    for s in sentences:
        words, offsets = units(s, unit)
        enc = encode(tokenizer, words, max_len)
        tags = unit_tags(s, unit, offsets)
        items.append({"sent": s, "words": words, "offsets": offsets, "ids": enc.input_ids, "pos": enc.first_positions,
                      "y": [label2id[t] for t in tags], "n_sub": enc.n_subwords})
    return items


@torch.no_grad()
def predict(model, items, id2label, pad_id, device, batch_size, unit):
    """Returns prediction rows (syllable spans) for items."""
    model.eval()
    rows = []
    decode = getattr(model, "decode", "argmax")
    if decode != "argmax":
        start, trans = (x.float().cpu() for x in (model.crf.scores() if decode == "crf" else model.constraints))
    for b in range(0, len(items), batch_size):
        chunk = items[b: b + batch_size]
        ids, mask, _ = make_batch([{**c, "y": [None] * len(c["pos"])} for c in chunk], pad_id, device)
        t0 = time.perf_counter()
        logits = model(ids, mask).float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / len(chunk)
        probs = torch.softmax(logits, dim=-1).cpu()
        emissions = None if decode == "argmax" else (logits if decode == "crf" else torch.log_softmax(logits, dim=-1)).cpu()
        for k, it in enumerate(chunk):
            tags, conf = [], []
            kept = [p for p in it["pos"] if p is not None]
            path = dict(zip(kept, viterbi(emissions[k, kept], start, trans))) if decode != "argmax" and kept else None
            for p in it["pos"]:
                if p is None:
                    tags.append("O")
                    conf.append(None)
                else:
                    if path is None:
                        pr, ix = probs[k, p].max(dim=-1)
                    else:  # the softmax probability of the chosen label
                        ix = path[p]
                        pr = probs[k, p, ix]
                    tags.append(id2label[int(ix)])
                    conf.append(round(float(pr), 4))
            spans, invalid = bio_spans(tags)
            syl = []
            for s, e, t in spans:
                a, z = it["offsets"][s][0], it["offsets"][e - 1][1]
                syl.append([a, z, t])
            s = it["sent"]
            rows.append({
                "id": s.id, "tokens_syllable": s.tokens_syllable, "tokens_word": s.tokens_word,
                "gold_spans": [[g.start, g.end, g.type] for g in s.gold_spans],
                "pred_spans": syl, "pred_mentions": None, "raw_generation": None,
                "parse_status": "ok", "parse_errors": {"invalid_bio": invalid} if invalid else {},
                "word_max_prob": conf, "latency_ms": round(ms, 3), "input_tokens": it["n_sub"], "output_tokens": None,
                "truncated_words": sum(1 for p in it["pos"] if p is None),
            })
    return rows


def backward_batch(model, items, pad_id, device, micro=0, fp16=False, scale=lambda x: x):
    """Accumulate the gradient of the mean token loss over `items`, `micro` sentences at a time (0 = all at once).

    Each chunk's summed loss is divided by the token count of the whole batch, so the gradient equals that of the
    full batch (up to dropout). Returns the batch loss."""
    ids, mask, y = make_batch(items, pad_id, device)
    n_tokens = (y != -100).sum().clamp(min=1)
    micro = micro or len(items)
    total = 0.0
    for m in range(0, len(items), micro):
        width = int(mask[m: m + micro].sum(1).max())  # drop padding this chunk does not need
        with torch.autocast(device.type, enabled=fp16 and device.type == "cuda", dtype=torch.float16):
            logits = model(ids[m: m + micro, :width], mask[m: m + micro, :width])
        gold = y[m: m + micro, :width]
        if getattr(model, "crf", None) is not None:
            loss = model.crf.nll(*pack_words(logits.float(), gold)) / n_tokens
        else:
            loss = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), gold.reshape(-1),
                                               ignore_index=-100, reduction="sum") / n_tokens
        scale(loss).backward()
        total += float(loss.detach())
    return total
