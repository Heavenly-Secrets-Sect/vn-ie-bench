"""Oracle tests: feed the gold labels through the exact encode -> decode path of the tagger and require the expected F1."""
from pathlib import Path

import pytest
import torch
from torch import nn

from vnie.contract import Contract
from vnie.phoner import load_split
from vnie.scorer import score
from vnie.tagger import label_inventory, predict, prepare, special_layout

ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_upload" / "phoner-covid19"


class FakeTok:
    """Word-level tokenizer with a prefix and a suffix token, like BERT-style models; T5-style has no prefix."""
    unk_token = "<unk>"

    def __init__(self, prefix=1, suffix=1):
        self.vocab, self.prefix, self.suffix = {}, prefix, suffix

    def tokenize(self, w):
        return [w[:3], w[3:]] if len(w) > 3 else [w]   # two subwords for long words

    def convert_tokens_to_ids(self, pieces):
        return [self.vocab.setdefault(p, len(self.vocab) + 10) for p in pieces]

    def __call__(self, text, add_special_tokens=True):
        ids = self.convert_tokens_to_ids(self.tokenize(text))
        return {"input_ids": ([0] * self.prefix + ids + [2] * self.suffix) if add_special_tokens else ids}


class OracleModel(nn.Module):
    """Returns one-hot logits at each word's first subword, taken from the labels prepared for the same items."""
    def __init__(self, items, n_labels):
        super().__init__()
        self.items, self.n, self.call = items, n_labels, 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, ids, mask, batch_size=64):
        chunk = self.items[self.call * batch_size:(self.call + 1) * batch_size]
        self.call += 1
        logits = torch.zeros(ids.shape[0], ids.shape[1], self.n)
        logits[:, :, 0] = 1.0
        for k, it in enumerate(chunk):
            for p, y in zip(it["pos"], it["y"]):
                if p is not None:
                    logits[k, p, :] = 0.0
                    logits[k, p, y] = 10.0
        return logits


def oracle_rows(sents, unit, prefix=1, suffix=1):
    labels, _ = label_inventory(sents)
    l2i = {l: i for i, l in enumerate(labels)}
    items = prepare(sents, FakeTok(prefix, suffix), unit, l2i, 256)
    model = OracleModel(items, len(labels))
    return predict(model, items, dict(enumerate(labels)), 0, torch.device("cpu"), 64, unit)


def test_special_layout():
    assert special_layout(FakeTok(1, 1)) == ([0], [2])
    assert special_layout(FakeTok(0, 1)) == ([], [2])


@pytest.mark.skipif(not ROOT.exists(), reason="PhoNER files are not in git")
@pytest.mark.parametrize("prefix", [1, 0])
def test_syllable_oracle_is_perfect(prefix):
    sents = load_split(ROOT, "dev")[:400]
    rows = oracle_rows(sents, "syllable", prefix=prefix)
    assert score(rows, Contract())["f1"] == 1.0


@pytest.mark.skipif(not ROOT.exists(), reason="PhoNER files are not in git")
def test_word_oracle_loses_only_spans_that_cut_words():
    sents = [s for s in load_split(ROOT, "test") if s.tokens_word is not None]
    rows = oracle_rows(sents, "word")
    r = score(rows, Contract())
    assert (r["micro"]["fn"], r["micro"]["fp"]) == (14, 14)  # the 14 gold spans that cut a word, snapped outward
    assert r["micro"]["tp"] == sum(len(s.gold_spans) for s in sents) - 14


@pytest.mark.parametrize("micro", [1, 3, 4])
def test_micro_batches_give_the_full_batch_gradient(micro):
    from transformers import XLMRobertaConfig, XLMRobertaModel
    from vnie.tagger import Tagger, backward_batch
    torch.manual_seed(0)
    enc = XLMRobertaModel(XLMRobertaConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                                           max_position_embeddings=40, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, pad_token_id=1))
    model = Tagger(enc, 16, 5, dropout=0.0).double()
    items = [{"ids": [int(x) for x in torch.randint(5, 50, (n,))], "pos": list(range(n)), "y": [i % 5 for i in range(n)]}
             for n in (3, 12, 7, 20, 5, 9, 1, 15)]  # uneven lengths: chunks hold different numbers of tokens

    def grads(m):
        model.zero_grad()
        loss = backward_batch(model, items, 1, torch.device("cpu"), m)
        return loss, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    full_loss, full = grads(0)
    loss, g = grads(micro)
    assert loss == pytest.approx(full_loss, abs=1e-6)
    assert full.norm() > 0.01 and torch.allclose(g, full, atol=1e-6)
