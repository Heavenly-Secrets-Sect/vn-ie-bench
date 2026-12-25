"""Dataset registry: the name given to --dataset decides the loader and which files are hashed into run_config.json."""
import random
from pathlib import Path

from . import phoner, vietmed

LOADERS = {"phoner": (phoner.load_split, "*.conll"), "vietmed": (vietmed.load_split, "*.jsonl")}


def load_split(dataset, root, split):
    return LOADERS[dataset][0](root, split)


def training_subset(sentences, fraction, seed):
    """Random part of the training set. The parts are nested: with one seed, 10% is inside 25%. Released order is kept."""
    if fraction >= 1:
        return sentences
    order = list(range(len(sentences)))
    random.Random(seed).shuffle(order)
    return [sentences[i] for i in sorted(order[: round(fraction * len(sentences))])]


def data_files(dataset, root):
    return sorted(Path(root).rglob(LOADERS[dataset][1]))
