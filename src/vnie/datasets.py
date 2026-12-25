"""Dataset registry: the name given to --dataset decides the loader and which files are hashed into run_config.json."""
from pathlib import Path

from . import phoner, vietmed

LOADERS = {"phoner": (phoner.load_split, "*.conll"), "vietmed": (vietmed.load_split, "*.jsonl")}


def load_split(dataset, root, split):
    return LOADERS[dataset][0](root, split)


def data_files(dataset, root):
    return sorted(Path(root).rglob(LOADERS[dataset][1]))
