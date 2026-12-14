# Higher-Order Topological Deep Learning vs. Standard GNNs

Course project comparing a **cellular message-passing network (CINLite)** with
**GCN** and **GIN** on molecular graphs (ZINC, MUTAG) under **matched parameter budgets**.
Molecules are lifted to 2-dimensional cell complexes: atoms = 0-cells, bonds = 1-cells,
rings (induced cycles of length ≤ 6) = 2-cells.

## Setup

Python 3.10–3.12, 64-bit. On Windows the default `python` may be an old 32-bit interpreter, so use the `py` launcher:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA wheel
pip install -r requirements.txt
python -m pytest tests/ -v                 # operator unit tests (B1 B2 = 0, n2 = 0, Hodge, batching)
```

ZINC and MUTAG are downloaded by PyG into `data/` on first use. Lifting the
dataset is a one-time step that takes a few minutes for ZINC on a laptop. The result is cached in `data/lifted/`.

## Commands

```bash
# one model (hidden_dim chosen automatically for ~100k parameters)
python -m src.train --dataset mutag --model cinlite
python -m src.train --dataset zinc  --model gin --epochs 200 --seed 0

# all 4 models, matched budget, results table + plots
python experiments/run_benchmark.py --dataset mutag --epochs 100
python experiments/run_benchmark.py --dataset zinc  --epochs 200 --seeds 0 1 2
python experiments/plot_results.py  --dataset zinc

# add seeds later: only the new ones are trained, the table averages all seeds on disk
python experiments/run_benchmark.py --dataset zinc  --epochs 200 --seeds 1 2
```
Models: `gcn`, `gin` (GINE with bond features), `cinlite`, `cinlite_no2` (ablation without rings).
Useful flags: `--hidden_dim`, `--num_layers` (3), `--target_params` (100000),
`--max_ring` (6), `--use_L0` (adds Hodge diffusion to CINLite), `--fold` (single MUTAG fold).

Outputs: `results/<dataset>/<model>_s<seed>.json` (full history),
`results/<dataset>_results.{csv,md}`, `results/<dataset>_{curves,tradeoff}.png`.

## Repository layout

| file | content |
|---|---|
| `src/lifting.py` | edge deduplication, ring extraction, B1/B2/L0/L1/L2/A0/A1, block-diagonal batching |
| `src/dataset.py` | PyG loading, lifting + caching, MUTAG 10-fold splits, loaders |
| `src/models_graph.py` | GCN, GIN (GINE), feature encoders |
| `src/models_topo.py` | CINLite, CINLiteNo2Cells |
| `src/train.py` | training / evaluation loop, timing, CLI |
| `src/utils.py` | seeding, parameter matching, metrics, peak memory |
| `experiments/` | benchmark runner and plots |
| `tests/test_operators.py` | unit tests of the topological operators |
| `scripts/pdf_to_md.py` | converts the papers in `Literatura/` to Markdown |

## Math summary

For a molecule with $n_0$ atoms, $n_1$ undirected bonds (PyG's duplicate directed
edges are merged into $(u,v)$ with $u<v$) and $n_2$ rings:

* $\mathbf{B}_1\in\mathbb{R}^{n_0\times n_1}$: $(\mathbf{B}_1)_{u,e}=-1$, $(\mathbf{B}_1)_{v,e}=+1$ for $e=(u\to v)$.
* $\mathbf{B}_2\in\mathbb{R}^{n_1\times n_2}$: $\pm1$ depending on whether walking around the ring
  agrees with the bond orientation. Then $\mathbf{B}_1\mathbf{B}_2=\mathbf{0}$, which is checked for every molecule.
* $\mathbf{L}_0=\mathbf{B}_1\mathbf{B}_1^\top$, $\mathbf{L}_1=\mathbf{B}_1^\top\mathbf{B}_1+\mathbf{B}_2\mathbf{B}_2^\top$,
  $\mathbf{L}_2=\mathbf{B}_2^\top\mathbf{B}_2$, with $\dim\ker\mathbf{L}_k=\beta_k$ (tested).
* Upper adjacencies: $\mathbf{A}_0=|\mathbf{B}_1||\mathbf{B}_1|^\top-\mathrm{diag}$ (atoms sharing a bond),
  $\mathbf{A}_1=|\mathbf{B}_2||\mathbf{B}_2|^\top-\mathrm{diag}$ (bonds sharing a ring).

One CINLite layer (sum aggregation as in GIN; every term is a sparse matrix product):

$$
\begin{aligned}
\mathbf{H}_0' &= \mathrm{MLP}_0\big((1+\epsilon_0)\mathbf{H}_0 + \mathbf{A}_0\mathbf{H}_0 + |\mathbf{B}_1|\mathbf{H}_1\big)\\
\mathbf{H}_1' &= \mathrm{MLP}_1\big((1+\epsilon_1)\mathbf{H}_1 + |\mathbf{B}_1|^\top\mathbf{H}_0 + \mathbf{A}_1\mathbf{H}_1 + |\mathbf{B}_2|\mathbf{H}_2\big)\\
\mathbf{H}_2' &= \mathrm{MLP}_2\big((1+\epsilon_2)\mathbf{H}_2 + |\mathbf{B}_2|^\top\mathbf{H}_1\big)
\end{aligned}
$$

Readout: sum-pool each cell dimension separately (acyclic molecules get a zero
vector for rings), concatenate, then a 2-layer MLP. `CINLiteNo2Cells` drops every
term that involves $\mathbf{H}_2$, $\mathbf{A}_1$ or $\mathbf{B}_2$.

## Deviations from the spec and from the CWN paper

* **Rings** are listed with `nx.chordless_cycles(G, length_bound=6)` (induced cycles,
  as in CWN), not `nx.cycle_basis`. A cycle basis depends on the node numbering and
  can contain non-chordless cycles.
* **Upper-adjacency messages** ($\mathbf{A}_0$, $\mathbf{A}_1$) are added to the
  spec's boundary/co-boundary messages. Without them an atom needs 2 layers to hear
  from a neighbouring atom. With them the model is close to the original CIN.
* **Training budget.** CWN trains ZINC for ~1000 epochs on a GPU. Here the default is 200 epochs
  on a CPU (ReduceLROnPlateau, patience 10, stop at lr < 1e-5), and rings are limited to
  k = 6 (CWN uses 18), so absolute MAEs are higher than in the paper.
* **MUTAG protocol**: we report the test accuracy of the *last* epoch, mean ± std
  over 10 stratified folds (seed 42). The optimistic GIN-paper protocol (best epoch of
  the fold-averaged test curve) is stored as `acc_gin_protocol` for reference.
* **GCN** cannot use bond features (GCNConv has no edge input).
* **Memory** on CPU is the peak RSS of the training process, so it includes the dataset and the
  interpreter. Every model runs in its own process, so the numbers are comparable.
  **Timing**: `compute_s_per_epoch` covers forward + backward + step only. Collation is the same for all models.
