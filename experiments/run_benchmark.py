"""
Run all 4 models (GCN, GIN, CINLite, CINLiteNo2Cells) with a matched parameter budget
and write a CSV + Markdown results table.

1. For every model, search the hidden_dim that brings its parameter count closest
   to --target_params, and check that all models are within +-10% of it.
2. Train every (model, seed) in its OWN process (python -m src.train ...), so
   the measured peak memory belongs to that model only.
3. Aggregate the JSON results into results/<dataset>_results.{csv,md}.
   ALL seeds found in results/<dataset>/ are included, so seeds can be added later:
   runs whose JSON already exists are skipped (use --overwrite to retrain them).

Examples:
    python experiments/run_benchmark.py --dataset mutag --epochs 100
    python experiments/run_benchmark.py --dataset zinc --epochs 200 --seeds 0 1 2
    python experiments/run_benchmark.py --dataset zinc --skip_train   # only re-aggregate
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.train import DEFAULTS, build_model  # noqa: E402
from src.utils import find_hidden_dim  # noqa: E402

ALL_MODELS = ["gcn", "gin", "cinlite", "cinlite_no2"]
NAMES = {"gcn": "GCN", "gin": "GIN (GINE)", "cinlite": "CINLite", "cinlite_no2": "CINLite-No2Cells"}


def match_budgets(args):
    """hidden_dim per model so that #params ~ target (+-10% is asserted)."""
    dims = {}
    for m in args.models:
        build = lambda d, m=m: build_model(m, args.dataset, d, args.num_layers,  # noqa: E731
                                           DEFAULTS[args.dataset]["pool"],
                                           DEFAULTS[args.dataset]["dropout"], args.max_ring)
        d, n = find_hidden_dim(build, args.target_params)
        dev = (n - args.target_params) / args.target_params
        dims[m] = d
        print(f"  {NAMES[m]:18s} hidden_dim={d:4d}  params={n:8,d}  ({dev:+.1%})")
        assert abs(dev) <= 0.10, f"{m}: parameter budget off by {dev:.1%}"
    return dims


def result_path(args, model, seed):
    return os.path.join(ROOT, "results", args.dataset, f"{model}_s{seed}.json")


def fmt(mean, std, digits=3):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def aggregate(args):
    """Collect JSON results into one row per model."""
    rows = []
    for m in args.models:
        pattern = os.path.join(ROOT, "results", args.dataset, f"{m}_s*.json")  # every seed on disk
        runs = [json.load(open(p)) for p in sorted(glob.glob(pattern))]
        if not runs:
            continue
        row = {"model": NAMES[m], "params": runs[0]["num_params"],
               "hidden_dim": runs[0]["config"]["hidden_dim"], "seeds": len(runs),
               "compute_s_per_epoch": np.mean([r["compute_time_per_epoch"] for r in runs]),
               "wall_s_per_epoch": np.mean([r["epoch_time"] for r in runs]),
               "peak_mem_mb": np.mean([r["peak_memory_mb"] for r in runs])}
        if args.dataset == "zinc":
            t = np.array([r["test_mae"] for r in runs])
            v = np.array([r["val_mae"] for r in runs])
            row.update(test_mae=fmt(t.mean(), t.std()), val_mae=fmt(v.mean(), v.std()),
                       best_epoch=int(np.mean([r["best_epoch"] for r in runs])))
        else:
            # mean +- std over the 10 folds (pooled over seeds if several)
            accs = np.array([f["acc"] for r in runs for f in r["per_fold"]])
            aucs = np.array([f["auc"] for r in runs for f in r["per_fold"]])
            row.update(acc=fmt(accs.mean(), accs.std()), roc_auc=fmt(np.nanmean(aucs), np.nanstd(aucs)),
                       acc_gin_protocol=f"{np.mean([r['acc_gin_protocol'] for r in runs]):.3f}")
        rows.append(row)
    return rows


def write_tables(args, rows):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    base = os.path.join(ROOT, "results", f"{args.dataset}_results")
    keys = list(rows[0].keys())
    with open(base + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fmt_cell = lambda v: f"{v:.2f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else v)  # noqa: E731
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt_cell(r[k]) for k in keys) + " |" for r in rows]
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write(f"## {args.dataset.upper()} (target budget {args.target_params:,} params)\n\n")
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved -> {base}.csv / .md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["zinc", "mutag"], default="mutag")
    p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--target_params", type=int, default=100_000)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--max_ring", type=int, default=6)
    p.add_argument("--overwrite", action="store_true", help="retrain even if the result exists")
    p.add_argument("--skip_train", action="store_true", help="only aggregate existing results")
    args = p.parse_args()

    if not args.skip_train:
        print(f"Matching parameter budgets (target {args.target_params:,}):")
        dims = match_budgets(args)
        for m in args.models:
            for s in args.seeds:
                if os.path.exists(result_path(args, m, s)) and not args.overwrite:
                    print(f">> {m} seed {s}: result exists, skipping (--overwrite to retrain)")
                    continue
                cmd = [sys.executable, "-W", "ignore", "-m", "src.train", "--dataset", args.dataset,
                       "--model", m, "--hidden_dim", str(dims[m]), "--num_layers", str(args.num_layers),
                       "--max_ring", str(args.max_ring), "--seed", str(s),
                       "--out", result_path(args, m, s)]
                if args.epochs:
                    cmd += ["--epochs", str(args.epochs)]
                print("\n>>", " ".join(cmd[3:]), flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True)
    rows = aggregate(args)
    if rows:
        write_tables(args, rows)
    else:
        print("no results found")


if __name__ == "__main__":
    main()
