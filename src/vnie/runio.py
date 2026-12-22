"""Run output layout: outputs/<system>_<dataset>_<variant>/seed_<s>/ (outputs/ is not in git).

predictions.jsonl  one row per test sentence (see formats.prediction_row; classification systems add token_logprobs or span_scores)
run_config.json    everything needed to answer a reviewer: command, git commit, versions, GPU, data hashes, hyperparameters
metrics.json       whatever the training loop computed; for reference only, reported numbers are re-scored with scorer.py
history.json       per-epoch dev scores and losses
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "numpy", "pyyaml", "seqeval", "vnie")


def run_dir(root, system, dataset, variant, seed):
    d = Path(root) / f"{system}_{dataset}_{variant}" / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return [{"name": torch.cuda.get_device_name(i), "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)}
                    for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return []


def write_run_config(directory, *, system, dataset, variant, seed, model_id, hyperparameters, data_files=(), decoding=None,
                     prompt_id=None, demo_ids=None, extra=None):
    """Call once at the start of a run; call update_run_config at the end with timings and best epoch."""
    cfg = {
        "system": system, "dataset": dataset, "variant": variant, "seed": seed,
        "command": " ".join(sys.argv),
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0], "platform": platform.platform(), "packages": versions(), "gpus": gpu_info(),
        "model_id": model_id, "hyperparameters": hyperparameters, "decoding": decoding, "prompt_id": prompt_id, "demo_ids": demo_ids,
        "data_sha256": {str(p): sha256(p) for p in data_files},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        cfg.update(extra)
    write_json(Path(directory) / "run_config.json", cfg)
    return cfg


def update_run_config(directory, **fields):
    path = Path(directory) / "run_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.update(fields)
    write_json(path, cfg)
