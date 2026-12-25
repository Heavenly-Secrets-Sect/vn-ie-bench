"""Run one session of experiments/run_plan.json on a Kaggle T4 x2 (offline) or locally.

    python scripts/run_session.py --session 1 [--budget-hours 9] [--dry-run]

Jobs are "<system>:<seed>" (PhoNER_COVID19) or "<system>:<seed>:<dataset>". Two workers, one per GPU (CUDA_VISIBLE_DEVICES), take jobs in order; a job is skipped when
its estimated time no longer fits the budget. After every finished job the results are re-zipped so a cut-off session
keeps what is done. Model and data folders are found by searching /kaggle/input; nothing is downloaded.
Hyperparameters below are PILOT DEFAULTS (docs/plan/pilot.md), not the final protocol.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SYSTEMS = {
    "cr_phobert_large": {"script": "train_tagger.py", "model": "phobert-large", "est_hours": 1.0,
                         "args": ["--unit", "word", "--epochs", "30", "--lr", "2e-5", "--batch-size", "16", "--fp16"]},
    "cr_xlmr_large": {"script": "train_tagger.py", "model": "xlm-roberta-large", "est_hours": 1.0,
                      "args": ["--unit", "syllable", "--epochs", "30", "--lr", "2e-5", "--batch-size", "16", "--fp16"]},
    "c6_vit5": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 0.7,
                "args": ["--unit", "syllable", "--arch", "t5", "--epochs", "30", "--lr", "5e-5", "--batch-size", "16"]},
    "g1_vit5": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 1.0,
                "args": ["--format", "inline", "--style", "square", "--epochs", "15", "--lr", "1e-4", "--batch-size", "16", "--micro-batch", "4"]},
    # pilot2 follow-up: same recipe as g1_vit5 but 30 epochs, the epoch count of the taggers (K1 compares equal training budgets).
    "g1_vit5_e30": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 3.5,
                    "args": ["--format", "inline", "--style", "square", "--variant", "inline-square-e30", "--epochs", "30", "--lr", "1e-4",
                             "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    # pilot4: the JSON format of G1, and a learning-rate check for both sides of K1 (selected on dev).
    "g1_vit5_json_e30": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 4.5,
        "args": ["--format", "json", "--style", "pair", "--variant", "json-pair-e30", "--epochs", "30", "--lr", "1e-4",
                 "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    "g1_vit5_e30_lr3e4": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 4.5,
        "args": ["--format", "inline", "--style", "square", "--variant", "inline-square-e30-lr3e4", "--epochs", "30", "--lr", "3e-4",
                 "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    "g1_vit5_e30_lr5e5": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 4.5,
        "args": ["--format", "inline", "--style", "square", "--variant", "inline-square-e30-lr5e5", "--epochs", "30", "--lr", "5e-5",
                 "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    "c6_vit5_lr2e5": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.0,
        "args": ["--unit", "syllable", "--arch", "t5", "--epochs", "30", "--lr", "2e-5", "--batch-size", "16"]},
    "c6_vit5_lr1e4": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.0,
        "args": ["--unit", "syllable", "--arch", "t5", "--epochs", "30", "--lr", "1e-4", "--batch-size", "16"]},
    # pilot5: 5e-5 won on dev at seed 42 and was the lowest rate tried for g1.
    "g1_vit5_e30_lr2e5": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 3.8,
        "args": ["--format", "inline", "--style", "square", "--variant", "inline-square-e30-lr2e5", "--epochs", "30", "--lr", "2e-5",
                 "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    "g1_vit5_json_e30_lr5e5": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 3.8,
        "args": ["--format", "json", "--style", "pair", "--variant", "json-pair-e30-lr5e5", "--epochs", "30", "--lr", "5e-5",
                 "--batch-size", "16", "--micro-batch", "4", "--eval-every", "2"]},
    # pilot6: recipe stated in the PhoNER paper (arXiv 2104.03879, section 4.1): Adam, fixed 5e-5, batch 32, up to 30 epochs, patience 5.
    "cr_phobert_large_paper": {"script": "train_tagger.py", "model": "phobert-large", "est_hours": 1.6,
        "args": ["--unit", "word", "--variant", "paper-recipe", "--epochs", "30", "--lr", "5e-5", "--head-lr", "5e-5", "--batch-size", "32", "--micro-batch", "16",
                 "--weight-decay", "0", "--schedule", "constant", "--patience", "5", "--fp16"]},
    "cr_xlmr_large_paper": {"script": "train_tagger.py", "model": "xlm-roberta-large", "est_hours": 1.6,
        "args": ["--unit", "syllable", "--variant", "paper-recipe", "--epochs", "30", "--lr", "5e-5", "--head-lr", "5e-5", "--batch-size", "32", "--micro-batch", "16",
                 "--weight-decay", "0", "--schedule", "constant", "--patience", "5", "--fp16"]},
    # pilot8: does the VietMed-NER deficit of c6 come from invalid tag sequences? Same recipe as c6_vit5, other decoding.
    "c6_vit5_viterbi": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.0,
        "args": ["--variant", "viterbi", "--decode", "viterbi", "--epochs", "30", "--unit", "syllable", "--arch", "t5", "--lr", "5e-5", "--batch-size", "16"]},
    "c6_vit5_crf": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.5,
        "args": ["--variant", "crf", "--decode", "crf", "--epochs", "30", "--unit", "syllable", "--arch", "t5", "--lr", "5e-5", "--batch-size", "16"]},
    "cr_xlmr_large_viterbi": {"script": "train_tagger.py", "model": "xlm-roberta-large", "est_hours": 1.6,
        "args": ["--unit", "syllable", "--variant", "viterbi", "--decode", "viterbi", "--epochs", "30", "--lr", "2e-5", "--batch-size", "16", "--fp16"]},
    # pilot8, data scale: 25% of train with the same number of updates and of dev evaluations as the full runs.
    "c6_vit5_f25": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.0,
        "args": ["--variant", "f25", "--train-fraction", "0.25", "--epochs", "120", "--eval-every", "4", "--unit", "syllable", "--arch", "t5", "--lr", "5e-5", "--batch-size", "16"]},
    "g1_vit5_f25": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 4.0,
        "args": ["--variant", "inline-square-f25", "--train-fraction", "0.25", "--epochs", "120", "--eval-every", "8", "--format", "inline", "--style", "square", "--lr", "5e-5", "--batch-size", "16", "--micro-batch", "4"]},
    # pilot8, data scale: 10% of train with the same number of updates and of dev evaluations as the full runs.
    "c6_vit5_f10": {"script": "train_tagger.py", "model": "vit5-base", "est_hours": 1.0,
        "args": ["--variant", "f10", "--train-fraction", "0.1", "--epochs", "300", "--eval-every", "10", "--unit", "syllable", "--arch", "t5", "--lr", "5e-5", "--batch-size", "16"]},
    "g1_vit5_f10": {"script": "train_seq2seq.py", "model": "vit5-base", "est_hours": 4.0,
        "args": ["--variant", "inline-square-f10", "--train-fraction", "0.1", "--epochs", "300", "--eval-every", "20", "--format", "inline", "--style", "square", "--lr", "5e-5", "--batch-size", "16", "--micro-batch", "4"]},
}
EST_FACTOR = {"phoner": 1.0, "vietmed": 0.6}  # measured in pilot7: c6 0.41, g1 0.60 of the PhoNER time
HF_IDS = {"phobert-large": "vinai/phobert-large", "xlm-roberta-large": "FacebookAI/xlm-roberta-large", "vit5-base": "VietAI/vit5-base"}
PHONER_GIT = "https://github.com/VinAIResearch/PhoNER_COVID19"
MODEL_TOKENS = {"phobert-large": ("phobert", "large"), "xlm-roberta-large": ("xlm", "large"), "vit5-base": ("vit5",)}


def find_dir(base, has, tokens=(), depth=8):
    """First folder under `base` that contains the file `has` and whose path contains every token (case-insensitive)."""
    base = Path(base)
    if not base.exists():
        return None
    for p in sorted(base.rglob(has)):
        if len(p.relative_to(base).parts) <= depth and all(t in str(p.parent).lower() for t in tokens):
            return p.parent
    return None


def resolve_model(key, input_dir="/kaggle/input", online=False):
    """Order: MODEL_<KEY> env, a folder attached under /kaggle/input, then (online only) the Hugging Face id."""
    env = os.environ.get("MODEL_" + key.upper().replace("-", "_"))
    if env:
        return env
    found = find_dir(input_dir, "config.json", MODEL_TOKENS[key])
    if found:
        return str(found)
    if online:
        return HF_IDS[key]  # gated checkpoints (PhoBERT-large) need HF_TOKEN in the environment
    raise FileNotFoundError(f"model '{key}' not found under {input_dir} (attach it to the notebook; see kaggle-run.yml offline.models)")


def download_phoner(dest):
    """Official source, fetched by whoever runs the session and so under VinAI's terms (research only, no redistribution)."""
    dest = Path(dest)
    if not (dest / "data" / "syllable").exists():
        subprocess.run(["git", "clone", "--depth", "1", PHONER_GIT, str(dest)], check=True)
    return str(dest / "data")


def download_vietmed(dest):
    """Text columns of the public Hugging Face release (pinned revision, checksums verified by the script)."""
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_vietmed.py"), "--out", str(dest), "--download"], check=True)
    return str(dest)


def parse_job(job):
    """(system, seed, dataset)"""
    name, seed, *rest = job.split(":")
    return name, seed, rest[0] if rest else "phoner"


def resolve_data(input_dir="/kaggle/input", online=False, download_dir=None, dataset="phoner"):
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    if dataset == "vietmed":
        local = ROOT / "data" / "vietmed-ner"
        if (local / "test.jsonl").exists():
            return str(local)
        if online:
            return download_vietmed(download_dir or tmp / "VietMed-NER")
        raise FileNotFoundError("VietMed-NER not found: run scripts/prepare_vietmed.py, or run with --online")
    found = find_dir(input_dir, "train_syllable.conll")
    if found:
        return str(found.parent)  # the folder that holds syllable/ and word/
    local = ROOT / "data" / "kaggle_upload" / "phoner-covid19"
    if local.exists():
        return str(local)
    if online:
        return download_phoner(download_dir or (tmp / "PhoNER_COVID19"))
    raise FileNotFoundError("PhoNER_COVID19 not found: attach the private dataset kit2003/vn-ie-phoner-covid19, or run with --online")


def job_command(job, data_root, out_root, model_path):
    name, seed, dataset = parse_job(job)
    s = SYSTEMS[name]
    return [sys.executable, "-u", str(ROOT / "scripts" / s["script"]), "--model", model_path, "--system", name, "--seed", seed,
            "--dataset", dataset, "--data-root", data_root, "--out-root", str(out_root), *s["args"]]


def fits(elapsed_h, est_h, budget_h):
    return elapsed_h + est_h <= budget_h


def pack(zip_path, out_root, extra_files):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(out_root).rglob("*")):
            if p.is_file() and "checkpoint" not in p.parts:
                z.write(p, p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name)
        for f in extra_files:
            if Path(f).exists():
                z.write(f, Path(f).name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--online", action="store_true", help="Internet is on: fall back to Hugging Face for models and to the official GitHub repo for PhoNER")
    ap.add_argument("--plan", default=str(ROOT / "experiments" / "run_plan.json"))
    a = ap.parse_args()
    plan = json.load(open(a.plan, encoding="utf-8"))
    sess = next(s for s in plan["sessions"] if s["session"] == a.session)
    budget = a.budget_hours or plan["budget_hours"]
    out_root = ROOT / "outputs"
    out_dir = Path(os.environ.get("CI_OUTPUT_DIR", ROOT))
    out_root.mkdir(exist_ok=True)
    zip_path = out_dir / f"results_{plan['round']}_s{a.session}.zip"
    log_path = out_root / f"session_{plan['round']}_s{a.session}.log"
    times_path = out_root / f"job_times_{plan['round']}_s{a.session}.csv"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    log(f"session {a.session} of round {plan['round']}: jobs {sess['jobs']}, budget {budget} h, GPUs seen {n_gpu}")
    if n_gpu < 1 and not (a.dry_run or os.environ.get("ALLOW_CPU")):
        log("ERROR: no GPU (Settings -> Accelerator -> GPU T4 x2). Stopping instead of training on CPU.")
        sys.exit(1)
    data_roots = {d: resolve_data(online=a.online, dataset=d) for d in sorted({parse_job(j)[2] for j in sess["jobs"]})}
    log(f"data: {data_roots}")

    queue, lock, t0 = list(sess["jobs"]), threading.Lock(), time.time()
    failed = []

    def worker(gpu):
        while True:
            with lock:
                if not queue:
                    return
                job = queue.pop(0)
                est = SYSTEMS[job.split(":")[0]]["est_hours"] * EST_FACTOR[parse_job(job)[2]]
                if not fits((time.time() - t0) / 3600, est, budget):
                    log(f"skip {job}: estimated {est} h does not fit the remaining budget")
                    failed.append(job)
                    continue
            try:
                cmd = job_command(job, data_roots[parse_job(job)[2]], out_root, resolve_model(SYSTEMS[job.split(":")[0]]["model"], online=a.online))
            except FileNotFoundError as e:
                log(f"skip {job}: {e}")
                failed.append(job)
                continue
            log(f"gpu{gpu} start {job}")
            if a.dry_run:
                log("dry run: " + " ".join(cmd))
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            if not a.online:
                env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            j0 = time.time()
            r = subprocess.run(cmd, env=env, cwd=ROOT)
            minutes = (time.time() - j0) / 60
            with lock:
                with open(times_path, "a", encoding="utf-8") as f:
                    f.write(f"{job},{minutes:.1f},{r.returncode}\n")
                if r.returncode != 0:
                    failed.append(job)
                log(f"gpu{gpu} finished {job} exit {r.returncode} after {minutes:.1f} min")
                pack(zip_path, out_root, [])

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, n_gpu))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not a.dry_run:
        pack(zip_path, out_root, [])
    log(f"session done; failed or skipped: {failed or 'none'}; zip: {zip_path}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
