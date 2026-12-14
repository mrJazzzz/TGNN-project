"""
Small helpers: seeding, parameter counting / matching, metrics, memory measurement.
"""
import os
import random
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def set_seed(seed):
    """Make runs reproducible (python, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_hidden_dim(build_fn, target, lo=4, hi=1024):
    """
    Find the hidden_dim whose parameter count is closest to `target`.

    `build_fn(hidden_dim) -> nn.Module`. The parameter count grows monotonically
    (roughly quadratically) with hidden_dim, so binary search finds the
    crossing point and we return the better of its two neighbours.

    Returns: (hidden_dim, num_params)
    """
    while lo < hi:  # smallest d with params(d) >= target
        mid = (lo + hi) // 2
        if count_params(build_fn(mid)) < target:
            lo = mid + 1
        else:
            hi = mid
    candidates = [d for d in (lo - 1, lo) if d >= 4]
    counts = {d: count_params(build_fn(d)) for d in candidates}
    best = min(candidates, key=lambda d: abs(counts[d] - target))
    return best, counts[best]


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def mae(pred, target):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(target))))


def accuracy_from_logits(logits, target):
    return float(np.mean((np.asarray(logits) > 0).astype(int) == np.asarray(target).astype(int)))


def roc_auc_from_logits(logits, target):
    target = np.asarray(target).astype(int)
    if len(np.unique(target)) < 2:  # AUC undefined if only one class is present
        return float("nan")
    return float(roc_auc_score(target, np.asarray(logits)))


# ----------------------------------------------------------------------------
# memory
# ----------------------------------------------------------------------------
def peak_memory_mb():
    """
    Peak memory of the current process in MB.

    * CUDA: peak allocated GPU memory by torch.
    * CPU:  peak resident set size of the whole process (includes the dataset
            and Python itself). It is only comparable between models when each
            model runs in its own process, which is what run_benchmark.py does.
    """
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2 ** 20
    if sys.platform == "win32":
        import psutil
        return psutil.Process(os.getpid()).memory_info().peak_wset / 2 ** 20
    import resource  # Linux: KB, macOS: bytes
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2 ** 20 if sys.platform == "darwin" else rss / 2 ** 10
