"""
Training / evaluation of one model on one dataset.

ZINC  : train on the 10k train split, select the epoch with the best validation
        MAE, report the test MAE of that epoch. Adam(1e-3) + ReduceLROnPlateau(0.5),
        stop early when lr < 1e-5 (benchmarking-gnns protocol, fewer epochs).
MUTAG : stratified 10-fold CV (seed 42). Each fold trains for a fixed number of
        epochs (Adam 1e-2, lr halved every 50 epochs). We report the test
        accuracy / ROC-AUC of the LAST epoch (mean +- std over folds). The
        optimistic GIN-paper protocol (epoch with the best mean test accuracy
        over folds) is also stored as `acc_gin_protocol`.

Timing: `compute_time` = forward + backward + optimizer step only (no data
loading / collation), averaged over epochs. `epoch_time` = full wall-clock epoch.

Examples:
    python -m src.train --dataset mutag --model cinlite --epochs 2
    python -m src.train --dataset zinc  --model gin --target_params 100000
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .dataset import DATASET_INFO, kfold_splits, load_dataset, make_loader
from .models_graph import GCN, GIN
from .models_topo import CINLite, CINLiteNo2Cells
from .utils import (accuracy_from_logits, count_params, find_hidden_dim, mae, peak_memory_mb,
                    roc_auc_from_logits, set_seed)

MODELS = {"gcn": GCN, "gin": GIN, "cinlite": CINLite, "cinlite_no2": CINLiteNo2Cells}

# Per-dataset defaults (overridable from the CLI).
DEFAULTS = {
    "zinc": dict(batch_size=128, lr=1e-3, epochs=200, dropout=0.0, pool="sum"),
    "mutag": dict(batch_size=32, lr=1e-2, epochs=100, dropout=0.5, pool="sum"),
}


def build_model(name, dataset, hidden_dim, num_layers=3, pool="sum", dropout=0.0,
                max_ring=6, use_L0=False):
    """Instantiate one of the 4 models for a dataset."""
    info = DATASET_INFO[dataset]
    kwargs = dict(hidden_dim=hidden_dim, num_layers=num_layers, pool=pool, dropout=dropout)
    if name.startswith("cinlite"):
        kwargs.update(max_ring=max_ring, use_L0=use_L0)
    return MODELS[name](info, **kwargs)


def run_epoch(model, loader, task, optimizer=None):
    """
    One pass over `loader`. If an optimizer is given, train; otherwise only evaluate.

    Returns (mean loss, predictions [n], targets [n], compute seconds).
    """
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.L1Loss() if task == "regression" else nn.BCEWithLogitsLoss()
    losses, preds, targets, compute = [], [], [], 0.0
    with torch.set_grad_enabled(train):
        for b in loader:
            y = b["y"].view(-1)  # [B]
            t0 = time.perf_counter()
            out = model(b)  # [B]
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            compute += time.perf_counter() - t0
            losses.append(loss.item() * y.numel())
            preds.append(out.detach())
            targets.append(y)
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return sum(losses) / len(targets), preds, targets, compute


def binary_metrics(preds, targets):
    return {"acc": accuracy_from_logits(preds, targets), "auc": roc_auc_from_logits(preds, targets)}


# ----------------------------------------------------------------------------
# ZINC
# ----------------------------------------------------------------------------
def train_zinc(args, splits):
    set_seed(args.seed)
    model = build_model(args.model, "zinc", args.hidden_dim, args.num_layers, args.pool,
                        args.dropout, args.max_ring, args.use_L0)
    loaders = {s: make_loader(splits[s], args.batch_size, shuffle=(s == "train"), seed=args.seed)
               for s in ("train", "val", "test")}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=args.patience)
    hist, best = [], {"val_mae": float("inf")}
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss, _, _, comp = run_epoch(model, loaders["train"], "regression", opt)
        ep_time = time.perf_counter() - t0
        _, pv, yv, _ = run_epoch(model, loaders["val"], "regression")
        _, pt, yt, _ = run_epoch(model, loaders["test"], "regression")
        val_mae, test_mae = mae(pv, yv), mae(pt, yt)
        sched.step(val_mae)
        lr = opt.param_groups[0]["lr"]
        hist.append(dict(epoch=epoch, train_loss=tr_loss, val_mae=val_mae, test_mae=test_mae,
                         lr=lr, epoch_time=ep_time, compute_time=comp))
        if val_mae < best["val_mae"]:  # model selection on validation MAE
            best = dict(epoch=epoch, val_mae=val_mae, test_mae=test_mae)
        if epoch % args.log_every == 0 or epoch == 1:
            print(f"[{args.model}] ep {epoch:4d} | train {tr_loss:.4f} | val {val_mae:.4f} | "
                  f"test {test_mae:.4f} | lr {lr:.1e} | {comp:.1f}s compute / {ep_time:.1f}s")
        if lr < args.min_lr:
            print(f"[{args.model}] lr < {args.min_lr:g} -> early stop at epoch {epoch}")
            break
    return {"metric": "mae", "test_mae": best["test_mae"], "val_mae": best["val_mae"],
            "best_epoch": best["epoch"], "history": hist, "num_params": count_params(model)}


# ----------------------------------------------------------------------------
# MUTAG
# ----------------------------------------------------------------------------
def train_mutag(args, splits):
    data = splits["all"]
    folds = kfold_splits(data, n_folds=10, seed=42)
    fold_ids = range(10) if args.fold < 0 else [args.fold]
    per_fold, histories = [], []
    for f in fold_ids:
        tr_idx, te_idx = folds[f]
        set_seed(args.seed)
        model = build_model(args.model, "mutag", args.hidden_dim, args.num_layers, args.pool,
                            args.dropout, args.max_ring, args.use_L0)
        tr = make_loader([data[i] for i in tr_idx], args.batch_size, shuffle=True, seed=args.seed + f)
        te = make_loader([data[i] for i in te_idx], args.batch_size, shuffle=False)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)
        hist = []
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            tr_loss, _, _, comp = run_epoch(model, tr, "binary", opt)
            ep_time = time.perf_counter() - t0
            sched.step()
            _, p, y, _ = run_epoch(model, te, "binary")
            m = binary_metrics(p, y)
            hist.append(dict(epoch=epoch, train_loss=tr_loss, test_acc=m["acc"], test_auc=m["auc"],
                             epoch_time=ep_time, compute_time=comp))
        per_fold.append({"fold": f, "acc": hist[-1]["test_acc"], "auc": hist[-1]["test_auc"]})
        histories.append(hist)
        print(f"[{args.model}] fold {f}: acc {per_fold[-1]['acc']:.3f} auc {per_fold[-1]['auc']:.3f}")

    accs = np.array([r["acc"] for r in per_fold])
    aucs = np.array([r["auc"] for r in per_fold])
    curve = np.array([[h["test_acc"] for h in hist] for hist in histories]).mean(0)  # [epochs]
    flat = [dict(h, fold=r["fold"]) for r, hist in zip(per_fold, histories) for h in hist]
    return {"metric": "acc", "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
            "auc_mean": float(np.nanmean(aucs)), "auc_std": float(np.nanstd(aucs)),
            "acc_gin_protocol": float(curve.max()), "gin_protocol_epoch": int(curve.argmax() + 1),
            "per_fold": per_fold, "history": flat, "num_params": count_params(model)}


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train GCN / GIN / CINLite on ZINC or MUTAG")
    p.add_argument("--dataset", choices=["zinc", "mutag"], default="mutag")
    p.add_argument("--model", choices=list(MODELS), default="cinlite")
    p.add_argument("--hidden_dim", type=int, default=None, help="if omitted: match --target_params")
    p.add_argument("--target_params", type=int, default=100_000)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--pool", choices=["sum", "mean"], default=None)
    p.add_argument("--patience", type=int, default=10, help="ZINC ReduceLROnPlateau patience")
    p.add_argument("--min_lr", type=float, default=1e-5, help="ZINC early-stop lr")
    p.add_argument("--max_ring", type=int, default=6)
    p.add_argument("--use_L0", action="store_true", help="CINLite: add Hodge diffusion W L0 H0")
    p.add_argument("--fold", type=int, default=-1, help="MUTAG: single fold (default: all 10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default=None, help="JSON result file")
    args = p.parse_args(argv)
    for k, v in DEFAULTS[args.dataset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.hidden_dim is None:
        args.hidden_dim, n = find_hidden_dim(
            lambda d: build_model(args.model, args.dataset, d, args.num_layers, args.pool,
                                  args.dropout, args.max_ring, args.use_L0),
            args.target_params)
        print(f"[{args.model}] hidden_dim={args.hidden_dim} -> {n:,} params "
              f"(target {args.target_params:,})")

    splits = load_dataset(args.dataset, args.data_root, args.max_ring, verbose=False)
    t0 = time.perf_counter()
    res = train_zinc(args, splits) if args.dataset == "zinc" else train_mutag(args, splits)
    hist = res["history"]
    res.update(config=vars(args), model=args.model, dataset=args.dataset,
               total_time=time.perf_counter() - t0,
               compute_time_per_epoch=float(np.mean([h["compute_time"] for h in hist])),
               epoch_time=float(np.mean([h["epoch_time"] for h in hist])),
               peak_memory_mb=peak_memory_mb())
    summary = {k: v for k, v in res.items() if k not in ("history", "per_fold", "config")}
    print(json.dumps(summary, indent=1))

    out = args.out or os.path.join("results", args.dataset, f"{args.model}_s{args.seed}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"saved -> {out}")
    return res


if __name__ == "__main__":
    main()
