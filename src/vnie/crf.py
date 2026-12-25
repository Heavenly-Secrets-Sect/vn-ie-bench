"""BIO-constrained decoding and a linear-chain CRF for the taggers.

Both work on word-level scores (batch, words, labels). In valid BIO an I-X label follows only B-X or I-X. "viterbi" keeps
the softmax tagger as trained and picks the best valid label sequence; the CRF also learns start and transition scores,
under the same hard constraints in training and in decoding.
"""
import torch
from torch import nn

FORBIDDEN = -1e4


def bio_constraints(labels):
    """(start, trans): 0 where allowed, FORBIDDEN where not; trans[i, j] is label i followed by label j."""
    n = len(labels)
    start, trans = torch.zeros(n), torch.zeros(n, n)
    for j, b in enumerate(labels):
        if b.startswith("I-"):
            start[j] = FORBIDDEN
            for i, a in enumerate(labels):
                if a == "O" or a[2:] != b[2:]:
                    trans[i, j] = FORBIDDEN
    return start, trans


def viterbi(scores, start, trans):
    """Best label sequence for one sentence; scores: (words, labels)."""
    best, back = scores[0] + start, []
    for t in range(1, len(scores)):
        m, ix = (best[:, None] + trans).max(0)
        best = m + scores[t]
        back.append(ix)
    path = [int(best.argmax())]
    for ix in reversed(back):
        path.append(int(ix[path[-1]]))
    return path[::-1]


class CRF(nn.Module):
    def __init__(self, labels):
        super().__init__()
        s, t = bio_constraints(labels)
        self.register_buffer("c_start", s)
        self.register_buffer("c_trans", t)
        self.start = nn.Parameter(torch.zeros(len(labels)))
        self.trans = nn.Parameter(torch.zeros(len(labels), len(labels)))

    def scores(self):
        return self.start + self.c_start, self.trans + self.c_trans

    def nll(self, emissions, y, mask):
        """Summed negative log-likelihood; mask is True for real words, which fill each row from the left."""
        start, trans = self.scores()
        rows = torch.arange(len(y), device=y.device)
        y = y.clamp(min=0)
        gold = start[y[:, 0]] + emissions[rows, 0, y[:, 0]]
        alpha = start + emissions[:, 0]
        for t in range(1, y.shape[1]):
            m = mask[:, t]
            gold = gold + torch.where(m, trans[y[:, t - 1], y[:, t]] + emissions[rows, t, y[:, t]], torch.zeros_like(gold))
            alpha = torch.where(m[:, None], torch.logsumexp(alpha[:, :, None] + trans, dim=1) + emissions[:, t], alpha)
        return (torch.logsumexp(alpha, dim=1) - gold).sum()


def pack_words(logits, y):
    """Keep only labelled positions (first subwords), moved to the left: (emissions, labels, mask)."""
    keep = y != -100
    n = int(keep.sum(1).max())
    order = torch.argsort((~keep).int(), dim=1, stable=True)[:, :n]
    return (logits.gather(1, order[:, :, None].expand(-1, -1, logits.shape[-1])), y.gather(1, order), keep.gather(1, order))
