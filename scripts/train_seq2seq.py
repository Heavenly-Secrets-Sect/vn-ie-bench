"""Train and evaluate ViT5 seq2seq NER (system G1) on one dataset (--dataset); writes the run directory like train_tagger.py.

    python3 scripts/train_seq2seq.py --model VietAI/vit5-base --system g1_vit5 --format inline --style square --seed 42 \
        --data-root data/kaggle_upload/phoner-covid19 --out-root outputs --epochs 15 --lr 1e-4

fp32 by default: T5 overflows in fp16, and a T4 has no bf16. Use --bf16 on an RTX. --smoke uses a tiny random T5 on CPU.
Selection: the epoch with the best dev micro F1 (reference contract) from greedy generation.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from transformers import T5Config, T5ForConditionalGeneration, get_linear_schedule_with_warmup  # noqa: E402

from vnie.contract import Contract  # noqa: E402
from vnie.datasets import LOADERS, data_files, load_split, training_subset  # noqa: E402
from vnie.runio import run_dir, update_run_config, write_json, write_jsonl, write_run_config  # noqa: E402
from vnie.scorer import score  # noqa: E402
from vnie.seq2seq import collate, encode_pairs, generate_rows, make_pair, normalizer_for, oracle_rows  # noqa: E402
from vnie.tagger import load_tokenizer, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--format", default="inline", choices=["inline", "json"])
    ap.add_argument("--style", default=None, help="inline: angle|square; json: dict|pair. Default square/pair (ViT5 cannot spell < { })")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--dataset", default="phoner", choices=sorted(LOADERS))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=0, help="split each batch into chunks of this size (gradient accumulation); 0 = no split")
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--max-source", type=int, default=320)
    ap.add_argument("--max-target", type=int, default=640)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--train-fraction", type=float, default=1.0, help="random part of the training set, drawn with --seed; the label set still comes from all of it")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.style = a.style or ("square" if a.format == "inline" else "pair")
    a.variant = a.variant or f"{a.format}-{a.style}"

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_dir(a.out_root, a.system, a.dataset, a.variant, a.seed)
    root = Path(a.data_root)
    train, dev, test = (load_split(a.dataset, root, s) for s in ("train", "dev", "test"))
    if a.limit_train:
        train, dev, test = train[: a.limit_train], dev[: a.limit_train], test[: a.limit_train]
    inventory = {g.type for s in train for g in s.gold_spans}
    train = training_subset(train, a.train_fraction, a.seed)

    tok = load_tokenizer(a.model)
    norm = normalizer_for(tok)
    tr, dv, te = ([make_pair(s, a.format, a.style, norm) for s in x] for x in (train, dev, test))
    trunc = [encode_pairs(x, tok, a.max_source, a.max_target) for x in (tr, dv, te)]
    ceiling = {n: score(oracle_rows(x, tok, a.format, a.style, inventory), Contract())["f1"] for n, x in (("dev", dv), ("test", te))}
    print("oracle ceiling through the tokenizer:", ceiling, "| truncated targets (train, dev, test):", trunc, flush=True)

    if a.smoke:
        cfg = T5Config(vocab_size=len(tok), d_model=32, d_ff=64, num_layers=2, num_decoder_layers=2, num_heads=2, d_kv=16,
                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, decoder_start_token_id=tok.pad_token_id)
        model = T5ForConditionalGeneration(cfg)
        a.epochs, a.batch_size, a.max_target = 2, 8, 64
    else:
        model = T5ForConditionalGeneration.from_pretrained(a.model)
    model.to(device)

    write_run_config(out, system=a.system, dataset=a.dataset, variant=a.variant, seed=a.seed, model_id=a.model,
                     hyperparameters={k: v for k, v in vars(a).items() if k not in ("data_root", "out_root")},
                     data_files=data_files(a.dataset, root), decoding={"num_beams": 1, "do_sample": False, "max_new_tokens": a.max_target},
                     extra={"train_sentences": len(train), "inventory": sorted(inventory), "oracle_f1_ceiling": ceiling, "truncated_targets": trunc,
                            "tokens_changed_by_normaliser": [sum(p["changed"] for p in x) for x in (tr, dv, te)], "smoke": a.smoke})

    nd = ["bias", "layer_norm.weight"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in nd)], "weight_decay": a.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in nd)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr)
    steps = a.epochs * math.ceil(len(tr) / a.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    use_bf16 = a.bf16 and device.type == "cuda"

    history, best, best_state, best_epoch, t_start = [], -1.0, None, 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(tr)).tolist()
        total = 0.0
        for b in range(0, len(order), a.batch_size):
            idx = order[b: b + a.batch_size]
            micro = a.micro_batch or len(idx)
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for m in range(0, len(idx), micro):
                chunk = idx[m: m + micro]
                src, mask, lab = collate([tr[i] for i in chunk], tok.pad_token_id, device)
                with torch.autocast(device.type, enabled=use_bf16, dtype=torch.bfloat16):
                    loss = model(input_ids=src, attention_mask=mask, labels=lab).loss
                (loss * len(chunk) / len(idx)).backward()
                batch_loss += float(loss.detach()) * len(chunk) / len(idx)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += batch_loss * len(idx)
        rec = {"epoch": epoch, "train_loss": total / len(tr), "minutes": (time.time() - t_start) / 60}
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            rows = generate_rows(model, dv, tok, a.format, a.style, inventory, device, a.eval_batch_size, a.max_target)
            r = score(rows, Contract())
            rec.update(dev_f1=r["f1"], dev_invalid_rows=r["invalid_rows"], dev_unplaced=r["mentions_not_in_input"])
            if r["f1"] > best:
                best, best_epoch = r["f1"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)
        print(json.dumps(rec), flush=True)
    model.load_state_dict(best_state)
    dev_rows = generate_rows(model, dv, tok, a.format, a.style, inventory, device, a.eval_batch_size, a.max_target)
    test_rows = generate_rows(model, te, tok, a.format, a.style, inventory, device, a.eval_batch_size, a.max_target)
    write_jsonl(out / "predictions.jsonl", test_rows)
    write_jsonl(out / "dev_predictions.jsonl", dev_rows)
    write_json(out / "history.json", history)
    write_json(out / "metrics.json", {"note": "reference only; report numbers re-scored with scripts/score.py", "best_epoch": best_epoch,
                                      "dev_f1": score(dev_rows, Contract())["f1"], "test_f1": score(test_rows, Contract())["f1"]})
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    update_run_config(out, best_epoch=best_epoch, train_minutes=(time.time() - t_start) / 60, peak_memory_gb=peak,
                      finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    print(f"done: best epoch {best_epoch}, dev F1 {best:.4f}, outputs in {out}")


if __name__ == "__main__":
    main()
