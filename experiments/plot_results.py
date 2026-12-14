"""
Plots for the benchmark results in results/<dataset>/*.json.

  results/<dataset>_curves.{pdf,png}    training curves (ZINC: val MAE; MUTAG: mean test acc over folds)
  results/<dataset>_tradeoff.{pdf,png}  score vs. #params and score vs. compute time per epoch

PDF is the vector version (used by the LaTeX report), PNG is for quick viewing.

Usage:
    python experiments/plot_results.py --dataset zinc
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, text stays selectable
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["gcn", "gin", "cinlite", "cinlite_no2"]
NAMES = {"gcn": "GCN", "gin": "GIN", "cinlite": "CINLite", "cinlite_no2": "CINLite-No2Cells"}
# Fixed categorical order (validated reference palette): color follows the model, never its rank.
COLORS = {"gcn": "#257de0", "gin": "#f47230", "cinlite": "#00b894", "cinlite_no2": "#f2a600"}
TEXT, GRID = "#333333", "#e6e6e6"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT)


def save(fig, name):
    """Save a figure as vector PDF and as PNG; returns the path without extension."""
    base = os.path.join(ROOT, "results", name)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=150)
    return base


def load(dataset):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(ROOT, "results", dataset, "*.json"))):
        r = json.load(open(path))
        runs[r["model"]].append(r)
    return {m: runs[m] for m in ORDER if m in runs}


def curve(run, dataset):
    """(epochs, values) of the main validation curve of one run."""
    h = run["history"]
    if dataset == "zinc":
        return np.array([x["epoch"] for x in h]), np.array([x["val_mae"] for x in h])
    by_epoch = defaultdict(list)  # MUTAG: average test accuracy over folds per epoch
    for x in h:
        by_epoch[x["epoch"]].append(x["test_acc"])
    ep = np.array(sorted(by_epoch))
    return ep, np.array([np.mean(by_epoch[e]) for e in ep])


def score(run, dataset):
    return run["test_mae"] if dataset == "zinc" else run["acc_mean"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["zinc", "mutag"], default="mutag")
    args = p.parse_args()
    runs = load(args.dataset)
    if not runs:
        raise SystemExit(f"no results in results/{args.dataset}/")
    metric = "Test MAE (lower is better)" if args.dataset == "zinc" else "Test accuracy (higher is better)"

    # ---- 1. training curves ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, rs in runs.items():
        for i, r in enumerate(rs):
            ep, v = curve(r, args.dataset)
            ax.plot(ep, v, color=COLORS[m], linewidth=2 if i == 0 else 1, alpha=1 if i == 0 else 0.4,
                    label=NAMES[m] if i == 0 else None)
    if args.dataset == "zinc":
        ax.set_yscale("log")
    style(ax, "Epoch", "Validation MAE" if args.dataset == "zinc" else "Mean test accuracy over 10 folds")
    # legend below the plot area, so it never covers a curve
    ax.legend(frameon=False, ncol=len(runs), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title(f"{args.dataset.upper()}: training curves", color=TEXT, loc="left")
    fig.tight_layout()
    out1 = save(fig, f"{args.dataset}_curves")

    # ---- 2. score vs. params / compute time (two separate panels, one axis each) --
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for m, rs in runs.items():
        s = np.array([score(r, args.dataset) for r in rs])
        n = np.mean([r["num_params"] for r in rs])
        t = np.mean([r["compute_time_per_epoch"] for r in rs])
        for ax, x in zip(axes, (n / 1e3, t)):
            ax.errorbar(x, s.mean(), yerr=s.std() if len(s) > 1 else None, fmt="o", markersize=9,
                        color=COLORS[m], markeredgecolor="white", markeredgewidth=2, capsize=4)
            ax.annotate(NAMES[m], (x, s.mean()), xytext=(8, 6), textcoords="offset points",
                        color=TEXT, fontsize=9)
    style(axes[0], "Trainable parameters (thousands)", metric)
    style(axes[1], "Compute time per training epoch (s)", "")
    axes[0].set_title(f"{args.dataset.upper()}: score vs. size and cost", color=TEXT, loc="left")
    fig.tight_layout()
    out2 = save(fig, f"{args.dataset}_tradeoff")
    print(f"saved -> {out1}.pdf/.png\nsaved -> {out2}.pdf/.png")


if __name__ == "__main__":
    main()
