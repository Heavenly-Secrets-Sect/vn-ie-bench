"""Common sentence format. Spans are over syllable tokens, end exclusive."""
from dataclasses import dataclass, field


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    type: str


@dataclass
class Sentence:
    id: str
    tokens_syllable: list
    gold_spans: list  # list[Span] over tokens_syllable
    tokens_word: list = None  # word tokens whose syllables are joined by "_"; None if unavailable or misaligned
    meta: dict = field(default_factory=dict)

    def to_row(self):
        return {
            "id": self.id,
            "tokens_syllable": self.tokens_syllable,
            "tokens_word": self.tokens_word,
            "gold_spans": [[s.start, s.end, s.type] for s in self.gold_spans],
        }
