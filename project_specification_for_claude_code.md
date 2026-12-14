# Project Specification: Higher-Order Topological Deep Learning vs. Standard GNNs

## 1. Project Overview & Goal

This is a graduate-level Deep Learning course project comparing **Cellular / Simplicial Message Passing Neural Networks** against standard **Graph Neural Networks (GCN, GIN)** on molecular graph benchmarks.

The core objective is **architectural and mathematical clarity** rather than brute-force hyperparameter tuning:

1. Lift 2D molecular graphs into **2-dimensional Cell Complexes** by lifting induced cycles/rings (length $\le 6$) into 2-cells.
2. Precompute and cache sparse incidence matrices ($\mathbf{B}_1, \mathbf{B}_2$) and Hodge Laplacians ($\mathbf{L}_0, \mathbf{L}_1, \mathbf{L}_2$) once per graph to ensure fast execution on a personal laptop (CPU or single consumer GPU).
3. Implement a clean, custom **Cellular Message Passing Network (CIN-lite)** in pure PyTorch / PyTorch Geometric using sparse matrix multiplications.
4. Compare **GCN**, **GIN**, and **CIN-lite** under **matched parameter budgets**, evaluating both predictive performance and computational overhead (runtime per epoch, memory, parameter count), including an ablation study with and without 2-cell message passing.

## 2. Coding Style & Engineering Constraints (CRITICAL FOR CLAUDE CODE)

* **Keep It Simple (KISS):** This is a course project, not an enterprise framework. Avoid over-engineering, abstract factory patterns, deep inheritance hierarchies, or complex configuration registries. Flat, procedural/modular Python scripts with standard `argparse` CLI flags are strongly preferred.
* **Thorough, Educational Comments:** Every module, class, and non-trivial function must include clear docstrings and inline comments explaining:
  * The mathematical meaning of operations (e.g., mapping boundary/coboundary operators $\mathbf{B}_1, \mathbf{B}_2$ and Hodge Laplacians $\mathbf{L}_k$ directly to code lines).
  * Tensor shapes at every major step (e.g., `# H_0: [N_0, hidden_dim], B_1: [N_0, N_1]`).
* **Pure PyTorch + SciPy Sparse:** Do not rely on fragile or heavy external topological wrappers (like `topomodelx` or `gudhi`) for core message passing—use `networkx` for cycle detection, `scipy.sparse` for matrix construction, and native `torch.sparse` / `torch_geometric` utilities so the code runs reliably out of the box on a laptop.

## 3. Environment, Packages & Reference Links

### 3.1. Exact Dependencies (`requirements.txt`)
```text
torch>=2.1.0
torch-geometric>=2.4.0
scipy>=1.11.0
networkx>=3.1
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
tqdm>=4.66.0
```

### 3.2. Reference Literature & Documentation Links
* **GIN (Xu et al., ICLR 2019):** https://arxiv.org/abs/1810.00826
* **MPSN / Simplicial Networks (Bodnar et al., ICML 2021):** https://arxiv.org/abs/2103.03212
* **CWN / Cellular Networks (Bodnar et al., NeurIPS 2021):** https://arxiv.org/abs/2106.12575
* **Hodge Laplacians on Graphs (Lim, SIAM Review 2020):** https://arxiv.org/abs/1507.05379
* **PyG `ZINC` Documentation:** https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.ZINC.html
* **PyG `TUDataset` Documentation:** https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.TUDataset.html

## 4. Datasets & Evaluation Protocols

Support two datasets via a unified CLI flag (`--dataset zinc` or `--dataset mutag`):

### Primary Dataset: `ZINC` (subset = 12,000 graphs)
* **PyG Loader:** `torch_geometric.datasets.ZINC(root='data/ZINC', subset=True, split=...)`
* **Input Features:**
  * `data.x`: `[num_nodes, 1]` integer atom types (`torch.long`, 28 atom types — embed via `nn.Embedding(28, hidden_dim)`).
  * `data.edge_attr`: `[num_edges]` integer bond types (`torch.long`, 4 bond types — embed via `nn.Embedding(4, hidden_dim)`).
* **Task:** Graph-level regression (predicting constrained solubility `data.y`, scalar float).
* **Splits:** Standard predefined splits (`train`: 10,000, `val`: 1,000, `test`: 1,000).
* **Metric:** **MAE (Mean Absolute Error)** on the test set (selecting checkpoint with best validation MAE).

### Secondary / Fast-Debug Dataset: `MUTAG` (188 graphs)
* **PyG Loader:** `torch_geometric.datasets.TUDataset(root='data/TUDataset', name='MUTAG')`
* **Input Features:**
  * `data.x`: `[num_nodes, 7]` one-hot float atom features (project via `nn.Linear(7, hidden_dim)`).
  * `data.edge_attr`: `[num_edges, 4]` one-hot float bond features (project via `nn.Linear(4, hidden_dim)`).
* **Task:** Binary graph classification (`data.y` in `{0, 1}`).
* **Splits:** Stratified 10-Fold Cross-Validation (fixed seed `42`).
* **Metrics:** **Accuracy** ($\text{mean} \pm \text{std}$ across 10 folds) and **ROC-AUC**.

## 5. Mathematical Formulation & Lifting Pipeline

For each input graph $G = (V, E)$ with $n_0 = |V|$ vertices and $n_1 = |E|$ undirected edges (note: PyG stores undirected edges as pairs of directed edges $(u, v)$ and $(v, u)$ — deduplicate to canonical undirected edges $u < v$ before constructing $\mathbf{B}_1$ and $\mathbf{B}_2$!):

### 5.1. Ring Lifting to 2-Cells
1. Convert $G$ to an undirected `networkx.Graph`.
2. Extract simple cycles / chordless rings of length $3 \le L \le 6$ (e.g., via `nx.cycle_basis` or bounded `nx.simple_cycles`). Let the set of extracted 2-cells be $C_2$ with $n_2 = |C_2|$.
3. Assign a canonical orientation to each 1-cell (edge $e = (u, v)$ with $u < v$) and each 2-cell (ordered cycle of vertices).

### 5.2. Sparse Incidence & Hodge Operators (Precomputed & Cached)
* **Vertex-Edge Incidence Matrix** $\mathbf{B}_1 \in \mathbb{R}^{n_0 \times n_1}$**:**
  $$(\mathbf{B}_1)_{v, e} = \begin{cases} -1 & \text{if } v \text{ is tail of } e \\ +1 & \text{if } v \text{ is head of } e \\ 0 & \text{otherwise} \end{cases}$$
* **Edge-Cell Incidence Matrix** $\mathbf{B}_2 \in \mathbb{R}^{n_1 \times n_2}$**:**
  $$(\mathbf{B}_2)_{e, c} = \begin{cases} +1 & \text{if } e \in \partial c \text{ with matching orientation} \\ -1 & \text{if } e \in \partial c \text{ with opposite orientation} \\ 0 & \text{otherwise} \end{cases}$$
  *(Verify fundamental boundary property:* $\mathbf{B}_1 \mathbf{B}_2 = \mathbf{0}$*).*
* **Hodge Laplacians:**
  * $\mathbf{L}_0 = \mathbf{B}_1 \mathbf{B}_1^\top$ (standard graph Laplacian on 0-cells)
  * $\mathbf{L}_1 = \mathbf{B}_1^\top \mathbf{B}_1 + \mathbf{B}_2 \mathbf{B}_2^\top$ (1-Hodge Laplacian on edges: lower + upper adjacency)
  * $\mathbf{L}_2 = \mathbf{B}_2^\top \mathbf{B}_2$ (2-Hodge Laplacian on 2-cells)

### 5.3. Initial Cell Features
* **0-cells ($\mathbf{H}^{(0)}_0 \in \mathbb{R}^{n_0 \times d}$):** Projection/embedding of node atom features `data.x`.
* **1-cells ($\mathbf{H}^{(0)}_1 \in \mathbb{R}^{n_1 \times d}$):** Projection/embedding of undirected edge bond features combined with endpoint node features $|\mathbf{B}_1|^\top \mathbf{H}^{(0)}_0$.
* **2-cells ($\mathbf{H}^{(0)}_2 \in \mathbb{R}^{n_2 \times d}$):** Mean aggregation of boundary edge features $\frac{1}{\text{len}(c)} |\mathbf{B}_2|^\top \mathbf{H}^{(0)}_1$ plus a linear projection of ring size $L \in \{3,4,5,6\}$.

## 6. Model Architectures (Matched Parameter Budget)

All models must accept `hidden_dim` and `num_layers` (default `3`) so total trainable parameters can be matched within $\pm 10\%$.

1. **Baseline 1 — `GCN`:**
   * Standard `GCNConv` stack + `BatchNorm1d` + `ReLU` + `global_add_pool` / `global_mean_pool` + 2-layer MLP readout.
2. **Baseline 2 — `GIN`:**
   * `GINEConv` (incorporating edge features) with 2-layer MLP per layer + `BatchNorm1d` + `ReLU` + global pooling + 2-layer MLP readout.
3. **Topological Model — `CINLite` (Cellular Isomorphism Network):**
   At each layer $l$, update representations across 0-, 1-, and 2-cells using unsigned incidence operators ($|\mathbf{B}_1|, |\mathbf{B}_2|$) and lightweight MLPs + `BatchNorm1d`:
   * **0-cell update:** Combines self $\mathbf{H}^{(l)}_0$ and incident edge messages $|\mathbf{B}_1|\mathbf{H}^{(l)}_1$ (plus optional Hodge diffusion $\mathbf{L}_0 \mathbf{H}^{(l)}_0$).
   * **1-cell update:** Combines self $\mathbf{H}^{(l)}_1$, boundary vertex messages $|\mathbf{B}_1|^\top \mathbf{H}^{(l)}_0$, and co-boundary 2-cell messages $|\mathbf{B}_2| \mathbf{H}^{(l)}_2$ (rings sharing the edge).
   * **2-cell update:** Combines self $\mathbf{H}^{(l)}_2$ and boundary edge messages $|\mathbf{B}_2|^\top \mathbf{H}^{(l)}_1$.
   * **Readout:** Global pooling separately on 0-cells, 1-cells, and 2-cells (handling graphs with $n_2 = 0$ gracefully via zero-vector padding), concatenated and passed through a 2-layer MLP readout.
4. **Ablation Variant — `CINLiteNo2Cells`:**
   * Identical to `CINLite`, except 2-cell updates and $|\mathbf{B}_2|\mathbf{H}^{(l)}_2$ messages are disabled. Isolates whether gains come from 2-cells or simply from edge-level message passing.

## 7. Repository Structure

Keep the file layout minimal and flat:

```text
topo_dl_project/
├── README.md                  # Setup instructions, CLI commands, and math summary
├── requirements.txt           # Exact dependencies
├── src/
│   ├── __init__.py
│   ├── lifting.py             # Edge deduplication, cycle extraction, B1/B2/L0/L1/L2 construction, batch collation
│   ├── dataset.py             # PyG dataset loading + disk caching of lifted complexes (.pt)
│   ├── models_graph.py        # Clean, commented GCN and GIN/GINE baselines
│   ├── models_topo.py         # Clean, commented CINLite and CINLiteNo2Cells models
│   ├── train.py               # Simple training/eval loops, LR scheduler, timing & parameter logging
│   └── utils.py               # Seeding, parameter counting, metric calculation
├── experiments/
│   ├── run_benchmark.py       # Runs all 4 models with matched param budgets and saves CSV/Markdown table
│   └── plot_results.py        # Generates training curves and parameter-vs-score comparison plots
└── tests/
    └── test_operators.py      # Unit tests verifying B1 @ B2 == 0 and acyclic graphs (n_2 == 0)
```

## 8. Edge Cases & Verification Checklist

1. **Directed vs. Undirected Edges in PyG:**
   * PyG graphs store each undirected bond twice (`(u, v)` and `(v, u)`). Deduplicate edges to canonical `(min(u,v), max(u,v))` pairs when building 1-cells so $n_1 = |E_{\text{undirected}}|$.
2. **Batching Disjoint Complexes:**
   * Implement a simple `collate_complexes` function that builds block-diagonal sparse matrices for $\mathbf{B}_1$ and $\mathbf{B}_2$ across a mini-batch, along with `batch_0`, `batch_1`, and `batch_2` index vectors.
3. **Graphs with Zero 2-Cells ($n_2 = 0$):**
   * Acyclic molecules have $n_2 = 0$. Ensure $\mathbf{B}_2$ has shape `(n_1, 0)` without crashing sparse matrix multiplications, and ensure graph-level pooling over `batch_2` outputs zeros of shape `(batch_size, hidden_dim)` for acyclic graphs.
4. **Topological Sanity Check:**
   * Assert `np.max(np.abs(B1 @ B2)) == 0` in `tests/test_operators.py` and during dataset preprocessing.