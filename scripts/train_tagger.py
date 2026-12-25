"""Train and evaluate a token-classification system (CR, C6) on one dataset (--dataset); writes the run directory.

    python3 scripts/train_tagger.py --model vinai/phobert-large --unit word --system cr_phobert_large --seed 42 \
        --data-root data/kaggle_upload/phoner-covid19 --out-root outputs --epochs 30 --lr 2e-5

--smoke runs a few steps with a randomly initialised tiny encoder (the real tokenizer is still used) on CPU.
Selection: the epoch with the best dev micro F1 under the reference contract; test predictions come from that epoch only.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoConfig, get_linear_schedule_with_warmup  # noqa: E402

from vnie.contract import Contract  # noqa: E402
from vnie.datasets import LOADERS, data_files, load_split, training_subset  # noqa: E402
from vnie.runio import run_dir, update_run_config, write_json, write_jsonl, write_run_config  # noqa: E402
from vnie.scorer import score  # noqa: E402
from vnie.tagger import (Tagger, backward_batch, label_inventory, load_encoder, load_tokenizer, predict, prepare, set_seed)  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or a local folder (Kaggle Model path)")
    ap.add_argument("--arch", default="auto", choices=["auto", "t5"])
    ap.add_argument("--unit", default="syllable", choices=["syllable", "word"])
    ap.add_argument("--system", required=True)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--dataset", default="phoner", choices=sorted(LOADERS))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=0, help="gradient accumulation: sentences per forward pass; 0 = whole batch")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--schedule", default="linear", choices=["linear", "constant"], help="linear: warmup then linear decay; constant: fixed learning rate, no warmup")
    ap.add_argument("--patience", type=int, default=0, help="stop after this many epochs in a row without a better dev F1; 0 = never")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--decode", default="argmax", choices=["argmax", "viterbi", "crf"], help="viterbi: best valid BIO sequence at test time; crf: also learn transitions")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--train-fraction", type=float, default=1.0, help="random part of the training set, drawn with --seed; the label set still comes from all of it")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_dir(a.out_root, a.system, a.dataset, a.variant, a.seed)
    root = Path(a.data_root)
    train, dev, test = (load_split(a.dataset, root, s) for s in ("train", "dev", "test"))
    if a.limit_train:
        train, dev, test = train[: a.limit_train], dev[: a.limit_train], test[: a.limit_train]
    if a.unit == "word":  # a few sentences have no aligned word tokens (1 in dev); they cannot be fed to a word-input system
        n0 = (len(train), len(dev), len(test))
        train, dev, test = ([s for s in x if s.tokens_word is not None] for x in (train, dev, test))
        dropped = [n - len(x) for n, x in zip(n0, (train, dev, test))]
    else:
        dropped = [0, 0, 0]
    labels, types = label_inventory(train)
    train = training_subset(train, a.train_fraction, a.seed)
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tokenizer = load_tokenizer(a.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    if a.smoke:
        cfg = AutoConfig.from_pretrained(a.model)
        small = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
        if a.arch == "t5":
            from transformers import T5Config, T5EncoderModel
            enc = T5EncoderModel(T5Config(vocab_size=len(tokenizer), d_model=32, d_ff=64, num_layers=2, num_heads=2, d_kv=16))
            hidden = 32
        else:
            from transformers import AutoModel
            for k, v in small.items():
                setattr(cfg, k, v)
            enc, hidden = AutoModel.from_config(cfg), 32
        a.epochs, a.batch_size = 2, 8
    else:
        enc, hidden = load_encoder(a.model, a.arch)
    model = Tagger(enc, hidden, len(labels), decode=a.decode, labels=labels).to(device)

    write_run_config(out, system=a.system, dataset=a.dataset, variant=a.variant, seed=a.seed, model_id=a.model,
                     hyperparameters={k: v for k, v in vars(a).items() if k not in ("data_root", "out_root")},
                     data_files=data_files(a.dataset, root),
                     extra={"labels": labels, "types": types, "sentences_dropped_no_word_tokens": dropped, "train_sentences": len(train), "smoke": a.smoke})

    tr = prepare(train, tokenizer, a.unit, label2id, a.max_len)
    dv = prepare(dev, tokenizer, a.unit, label2id, a.max_len)
    te = prepare(test, tokenizer, a.unit, label2id, a.max_len)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}], weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(tr) / a.batch_size)
    if a.schedule == "constant":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    else:
        sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=a.fp16 and device.type == "cuda")
    ref = Contract()

    history, best, best_state, t_start = [], -1.0, None, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(tr)).tolist()
        total = 0.0
        for b in range(0, len(order), a.batch_size):
            items = [tr[i] for i in order[b: b + a.batch_size]]
            opt.zero_grad(set_to_none=True)
            loss = backward_batch(model, items, pad_id, device, a.micro_batch, a.fp16, scaler.scale)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss * len(items)
        if epoch % a.eval_every and epoch != a.epochs:
            history.append({"epoch": epoch, "train_loss": total / len(tr), "minutes": (time.time() - t_start) / 60})
            print(json.dumps(history[-1]), flush=True)
            continue
        dev_rows = predict(model, dv, id2label, pad_id, device, 64, a.unit)
        f1 = score(dev_rows, ref)["f1"]
        history.append({"epoch": epoch, "train_loss": total / len(tr), "dev_f1": f1, "minutes": (time.time() - t_start) / 60})
        print(json.dumps(history[-1]), flush=True)
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif a.patience and epoch - best_epoch >= a.patience:
            print(f"early stop: no better dev F1 since epoch {best_epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    dev_rows = predict(model, dv, id2label, pad_id, device, 64, a.unit)
    test_rows = predict(model, te, id2label, pad_id, device, 64, a.unit)
    write_jsonl(out / "predictions.jsonl", test_rows)
    write_jsonl(out / "dev_predictions.jsonl", dev_rows)
    write_json(out / "history.json", history)
    write_json(out / "metrics.json", {"note": "reference only; report numbers re-scored with scripts/score.py", "best_epoch": best_epoch,
                                      "dev_f1": score(dev_rows, ref)["f1"], "test_f1": score(test_rows, ref)["f1"]})
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    update_run_config(out, best_epoch=best_epoch, train_minutes=(time.time() - t_start) / 60, peak_memory_gb=peak,
                      finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    print(f"done: best epoch {best_epoch}, dev F1 {best:.4f}, outputs in {out}")


if __name__ == "__main__":
    main()
