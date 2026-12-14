"""
Dataset loading + one-time lifting to cell complexes + disk caching.

* ZINC (subset, 12k molecules): graph regression (constrained solubility), MAE,
  predefined train / val / test splits (10k / 1k / 1k).
* MUTAG (188 molecules): binary graph classification, stratified 10-fold CV (seed 42).

Every PyG graph is lifted ONCE with `lifting.lift_graph` (canonical edges, rings,
B1/B2, L0/L1/L2, upper adjacencies). The list of lifted complexes is cached to
`data/lifted/<name>_k<max_ring>.pt`, so later runs only load it.

All models (GCN, GIN, CINLite, ...) consume the SAME collated batches
(`lifting.collate_complexes`): baselines use `edge_index`/`batch_0`, CINLite uses
the sparse operators. Splits, batches and timings are therefore directly comparable.
"""
import os
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

from .lifting import collate_complexes, lift_graph

# Static description of the input features of each dataset, used by the encoders.
#   kind='embed'  -> integer categories, nn.Embedding(num, d)
#   kind='linear' -> float (one-hot) vectors, nn.Linear(num, d)
DATASET_INFO = {
    "zinc": {"task": "regression", "node": ("embed", 28), "edge": ("embed", 4), "metric": "mae"},
    "mutag": {"task": "binary", "node": ("linear", 7), "edge": ("linear", 4), "metric": "acc"},
}


def lift_pyg_dataset(pyg_dataset, max_ring, desc="lifting"):
    """
    Lift every graph of a PyG dataset into a cell complex (numpy dict, see lift_graph).

    Node features `x` and targets `y` are attached to the complex dict.
    ZINC: x [n0, 1] long -> stored as [n0] long;  edge_attr [E] long.
    MUTAG: x [n0, 7] float;  edge_attr [E, 4] float.
    The sanity check B1 @ B2 == 0 runs inside lift_graph for every molecule.
    """
    complexes = []
    for data in tqdm(pyg_dataset, desc=desc, leave=False):
        ea = data.edge_attr.numpy() if data.edge_attr is not None else None
        cx = lift_graph(data.edge_index.numpy(), data.num_nodes, edge_attr=ea, max_ring=max_ring)
        x = data.x.numpy()
        cx["x"] = x.reshape(-1) if x.shape[1] == 1 else x  # ZINC atom types -> [n0]
        cx["y"] = data.y.numpy().astype(np.float32).reshape(-1)  # [1]
        del cx["rings"]  # vertex tuples are not needed for training (kept implicitly in B2)
        complexes.append(cx)
    return complexes


def complex_stats(complexes):
    """Simple statistics of a list of lifted complexes (printed after lifting)."""
    n = np.array([[c["n0"], c["n1"], c["n2"]] for c in complexes])
    sizes = np.concatenate([c["ring_size"] for c in complexes]) if n[:, 2].sum() else np.zeros(0)
    return {
        "graphs": len(complexes),
        "avg_n0": float(n[:, 0].mean()), "avg_n1": float(n[:, 1].mean()), "avg_n2": float(n[:, 2].mean()),
        "frac_acyclic": float((n[:, 2] == 0).mean()),
        "ring_size_hist": {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
    }


def load_dataset(name, root="data", max_ring=6, verbose=True):
    """
    Load + lift (+ cache) a dataset.

    Returns:
        zinc : {'train': [...], 'val': [...], 'test': [...]}  lists of complexes
        mutag: {'all': [...]}                                  (use `kfold_splits`)
    """
    name = name.lower()
    cache = os.path.join(root, "lifted", f"{name}_k{max_ring}.pt")
    if os.path.exists(cache):
        # Our own file -> safe to unpickle numpy arrays (weights_only=False).
        splits = torch.load(cache, weights_only=False)
    else:
        from torch_geometric.datasets import ZINC, TUDataset
        t0 = time.time()
        if name == "zinc":
            splits = {s: lift_pyg_dataset(ZINC(os.path.join(root, "ZINC"), subset=True, split=s),
                                          max_ring, desc=f"lifting ZINC/{s}")
                      for s in ("train", "val", "test")}
        elif name == "mutag":
            ds = TUDataset(os.path.join(root, "TUDataset"), name="MUTAG")
            splits = {"all": lift_pyg_dataset(ds, max_ring, desc="lifting MUTAG")}
        else:
            raise ValueError(f"unknown dataset {name!r}")
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.save(splits, cache)
        if verbose:
            print(f"[dataset] lifted {name} in {time.time() - t0:.1f}s -> {cache}")
    if verbose:
        for split, cxs in splits.items():
            print(f"[dataset] {name}/{split}: {complex_stats(cxs)}")
    return splits


def kfold_splits(complexes, n_folds=10, seed=42):
    """Stratified K-fold indices (MUTAG protocol): list of (train_idx, test_idx)."""
    y = np.array([int(c["y"][0]) for c in complexes])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def make_loader(complexes, batch_size, shuffle, seed=0):
    """
    torch DataLoader over lifted complexes; batches are built by collate_complexes.

    Without shuffling (val / test) the batches never change, so we collate them
    ONCE and return a plain list of batch dicts. This saves the collation cost
    at every evaluation epoch.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(complexes, batch_size=batch_size, shuffle=shuffle,
                        collate_fn=collate_complexes, generator=g)
    return loader if shuffle else list(loader)
