import itertools

import pytest
import torch

from vnie.crf import CRF, FORBIDDEN, bio_constraints, pack_words, viterbi
from vnie.datasets import training_subset

LABELS = ["O", "B-A", "I-A", "B-B", "I-B"]


def valid(path):
    tags = [LABELS[i] for i in path]
    return all(not t.startswith("I-") or (i > 0 and tags[i - 1] != "O" and tags[i - 1][2:] == t[2:]) for i, t in enumerate(tags))


def total(e, path, start, trans):
    return start[path[0]] + sum(e[t, p] for t, p in enumerate(path)) + sum(trans[a, b] for a, b in zip(path, path[1:]))


@pytest.mark.parametrize("n", [1, 2, 4])
def test_viterbi_and_likelihood_match_enumeration(n):
    torch.manual_seed(n)
    crf = CRF(LABELS).double()
    torch.nn.init.normal_(crf.trans)
    torch.nn.init.normal_(crf.start)
    start, trans = (x.detach() for x in crf.scores())
    e = torch.randn(n, 5, dtype=torch.double)
    paths = [p for p in itertools.product(range(5), repeat=n) if valid(p)]
    s = torch.stack([total(e, p, start, trans) for p in paths])
    best = viterbi(e, start, trans)
    assert valid(best) and tuple(best) == paths[int(s.argmax())]
    # a padded two-sentence batch gives the sum of the two separate losses
    y = torch.tensor([list(paths[-1]) + [-100] * 2, [0] * (n + 2)])
    pad = torch.cat([e, torch.full((2, 5), 7.0, dtype=torch.double)])
    f = torch.randn(n + 2, 5, dtype=torch.double)
    both = crf.nll(torch.stack([pad, f]), y, y != -100)
    one = torch.logsumexp(s, 0) - s[-1]
    two = crf.nll(f[None], y[1:], y[1:] != -100)
    assert both.item() == pytest.approx((one + two).item(), abs=1e-6)


def test_viterbi_repairs_a_stray_i():
    start, trans = bio_constraints(LABELS)
    assert start[2] == FORBIDDEN and trans[1, 2] == 0 and trans[3, 2] == FORBIDDEN and trans[0, 4] == FORBIDDEN
    e = torch.log_softmax(torch.tensor([[0., 5, 0, 0, 0], [0., 0, 3, 0, 4]]), -1)  # argmax: B-A I-B
    assert viterbi(e, start, trans) == [1, 2]


def test_pack_words():
    y = torch.tensor([[-100, 1, -100, 2], [3, -100, -100, -100]])
    e, g, m = pack_words(torch.arange(8.).reshape(2, 4, 1), y)
    assert g[0].tolist() == [1, 2] and g[1, 0] == 3 and m.tolist() == [[True, True], [True, False]] and e[0, :, 0].tolist() == [1, 3]


def test_training_subset_is_nested_and_seeded():
    x = list(range(1000))
    a, b = training_subset(x, 0.1, 42), training_subset(x, 0.25, 42)
    assert len(a) == 100 and len(b) == 250 and set(a) < set(b) and a == sorted(a)
    assert training_subset(x, 0.1, 123) != a and training_subset(x, 1.0, 1) is x
