"""
Unit tests for the lifting pipeline (src/lifting.py).

Main properties checked:
  * B1 @ B2 == 0 (boundary of a boundary is zero) on hand-made and random graphs,
  * correct cell counts (n0, n1, n2) incl. PyG-style duplicated edges,
  * graphs without cycles (n2 = 0): shapes (n1, 0), no crash in sparse matmul,
    zero vectors after pooling over 2-cells,
  * Hodge theory sanity: dim ker L0 = #components, dim ker L1 = beta_1,
  * block-diagonal batching keeps everything consistent.

Run:  python -m pytest tests/ -v
"""
import os
import sys

import networkx as nx
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.lifting import (OPERATOR_DIMS, canonical_edges, canonical_ring,  # noqa: E402
                         collate_complexes, lift_graph, operator)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pyg_edge_index(edge_list):
    """Undirected edge list -> PyG-style edge_index [2, 2E] containing both directions."""
    e = np.array(edge_list, dtype=np.int64).reshape(-1, 2)
    return np.concatenate([e, e[:, ::-1]], axis=0).T


def lift(edge_list, n, max_ring=6, edge_attr=None):
    return lift_graph(pyg_edge_index(edge_list), n, edge_attr=edge_attr, max_ring=max_ring)


def dense(cx, name):
    return operator(cx, name).toarray()


def kernel_dim(M, tol=1e-8):
    """dim ker M for a symmetric PSD matrix (number of ~zero eigenvalues)."""
    if M.shape[0] == 0:
        return 0
    return int(np.sum(np.abs(np.linalg.eigvalsh(M)) < tol))


CYCLE = lambda n: [(i, (i + 1) % n) for i in range(n)]  # noqa: E731
TRIANGLE = (CYCLE(3), 3)
SQUARE = (CYCLE(4), 4)
# Naphthalene skeleton: two hexagons sharing the bond 0-1.
NAPHTHALENE = (CYCLE(6) + [(0, 6), (6, 7), (7, 8), (8, 9), (9, 1)], 10)
# Square with a diagonal: 2 triangles, the 4-cycle is NOT chordless.
SQUARE_DIAG = (CYCLE(4) + [(0, 2)], 4)
# Hexagon with a chord 0-3: two chordless 4-cycles, the 6-cycle is not chordless.
HEXAGON_CHORD = (CYCLE(6) + [(0, 3)], 6)
PATH = ([(0, 1), (1, 2), (2, 3)], 4)
STAR = ([(0, 1), (0, 2), (0, 3), (0, 4)], 5)


# ---------------------------------------------------------------------------
# 1. Boundary property B1 B2 = 0 and cell counts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("graph, n2_expected, ring_sizes", [
    (TRIANGLE, 1, [3]),
    (SQUARE, 1, [4]),
    (NAPHTHALENE, 2, [6, 6]),
    (SQUARE_DIAG, 2, [3, 3]),
    (HEXAGON_CHORD, 2, [4, 4]),
    ((CYCLE(5), 5), 1, [5]),
])
def test_boundary_of_boundary_is_zero(graph, n2_expected, ring_sizes):
    edges, n = graph
    cx = lift(edges, n)
    B1, B2 = dense(cx, "B1"), dense(cx, "B2")
    assert cx["n0"] == n and cx["n1"] == len(edges)
    assert cx["n2"] == n2_expected
    assert sorted(cx["ring_size"].tolist()) == ring_sizes
    assert B1.shape == (cx["n0"], cx["n1"]) and B2.shape == (cx["n1"], cx["n2"])
    assert np.max(np.abs(B1 @ B2)) == 0  # the spec's sanity check


@pytest.mark.parametrize("seed", range(10))
def test_boundary_of_boundary_random_graphs(seed):
    G = nx.gnm_random_graph(14, 22, seed=seed)
    cx = lift(list(G.edges()), G.number_of_nodes(), max_ring=8)
    B1, B2 = dense(cx, "B1"), dense(cx, "B2")
    assert np.max(np.abs(B1 @ B2)) == 0 if cx["n2"] > 0 else B2.shape == (cx["n1"], 0)
    # every listed ring is chordless: its vertices induce exactly a cycle
    for ring in cx["rings"]:
        H = G.subgraph(ring)
        assert H.number_of_edges() == len(ring) and all(d == 2 for _, d in H.degree())


def test_incidence_structure_and_orientation():
    cx = lift(*NAPHTHALENE)
    B1, B2 = dense(cx, "B1"), dense(cx, "B2")
    # each edge (u<v) has exactly -1 at its tail u and +1 at its head v
    for e, (u, v) in enumerate(cx["edges"]):
        assert u < v and B1[u, e] == -1 and B1[v, e] == 1 and np.abs(B1[:, e]).sum() == 2
    # each ring column has one +-1 per boundary edge
    assert (np.abs(B2).sum(axis=0) == cx["ring_size"]).all()
    # the shared bond (0, 1) lies on both rings
    shared = [e for e, (u, v) in enumerate(cx["edges"]) if (u, v) == (0, 1)][0]
    assert np.abs(B2[shared]).sum() == 2


def test_canonical_ring_is_rotation_and_reflection_invariant():
    assert canonical_ring((5, 2, 9, 7)) == (2, 5, 7, 9)
    assert canonical_ring((2, 9, 7, 5)) == (2, 5, 7, 9)
    assert canonical_ring((9, 7, 5, 2)) == (2, 5, 7, 9)


# ---------------------------------------------------------------------------
# 2. Edge deduplication (PyG stores every bond twice)
# ---------------------------------------------------------------------------
def test_pyg_duplicate_edges_are_merged():
    edges, n = NAPHTHALENE
    ei = pyg_edge_index(edges)  # [2, 2E]
    attr = np.arange(ei.shape[1])  # distinct attribute per directed edge
    und, attr_und = canonical_edges(ei, attr)
    assert und.shape == (len(edges), 2)  # n1 = |E_directed| / 2
    assert (und[:, 0] < und[:, 1]).all()
    assert len({tuple(e) for e in und}) == len(edges)
    assert attr_und.shape == (len(edges),)
    # duplicates also inside one direction and self-loops are dropped
    ei2 = np.array([[0, 1, 1, 0, 2], [1, 0, 0, 1, 2]])
    und2, _ = canonical_edges(ei2)
    assert und2.tolist() == [[0, 1]]


# ---------------------------------------------------------------------------
# 3. Acyclic graphs (n2 = 0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("graph", [PATH, STAR, ([], 1), ([(0, 1)], 3)])
def test_acyclic_graphs(graph):
    edges, n = graph
    cx = lift(edges, n)
    assert cx["n2"] == 0
    B1, B2 = dense(cx, "B1"), dense(cx, "B2")
    assert B2.shape == (cx["n1"], 0)
    assert dense(cx, "L2").shape == (0, 0)
    assert np.allclose(dense(cx, "L1"), B1.T @ B1)  # no upper part without rings
    assert np.abs(B1 @ B2).size == 0  # [n0, 0]
    assert dense(cx, "A1").sum() == 0


def test_seven_ring_is_not_lifted_with_max_ring_6():
    cx6 = lift(CYCLE(7), 7, max_ring=6)
    cx7 = lift(CYCLE(7), 7, max_ring=7)
    assert cx6["n2"] == 0 and cx7["n2"] == 1


# ---------------------------------------------------------------------------
# 4. Hodge Laplacians
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("graph, max_ring, beta0, beta1", [
    (NAPHTHALENE, 6, 1, 0),  # both holes filled
    ((CYCLE(7), 7), 6, 1, 1),  # 7-ring not lifted -> one unfilled hole
    (PATH, 6, 1, 0),
    (([(0, 1), (2, 3)], 5), 6, 3, 0),  # 2 edges + isolated vertex = 3 components
    ((CYCLE(3) + [(3, 4), (4, 5), (5, 6), (6, 3)], 7), 6, 2, 0),
])
def test_hodge_laplacians(graph, max_ring, beta0, beta1):
    edges, n = graph
    cx = lift(edges, n, max_ring=max_ring)
    B1, B2 = dense(cx, "B1"), dense(cx, "B2")
    L0, L1, L2 = dense(cx, "L0"), dense(cx, "L1"), dense(cx, "L2")
    # definitions
    assert np.allclose(L0, B1 @ B1.T)
    assert np.allclose(L1, B1.T @ B1 + B2 @ B2.T)
    assert np.allclose(L2, B2.T @ B2)
    # L0 = D - A with A the unsigned vertex adjacency
    A0 = dense(cx, "A0")
    assert np.allclose(L0, np.diag(A0.sum(1)) - A0)
    # Hodge theorem: dim ker L_k = beta_k
    assert kernel_dim(L0) == beta0
    assert kernel_dim(L1) == beta1
    # Euler-type check: beta_1 = n1 - n0 + beta_0 - rank(B2)
    rank_B2 = np.linalg.matrix_rank(B2) if cx["n2"] else 0
    assert beta1 == cx["n1"] - cx["n0"] + beta0 - rank_B2


def test_upper_adjacency_of_edges():
    cx = lift(*NAPHTHALENE)
    A1, B2 = dense(cx, "A1"), dense(cx, "B2")
    absB2 = np.abs(B2)
    expected = absB2 @ absB2.T
    np.fill_diagonal(expected, 0)
    assert np.allclose(A1, expected)
    # the shared bond is ring-adjacent to the other 5 + 5 bonds
    shared = [e for e, (u, v) in enumerate(cx["edges"]) if (u, v) == (0, 1)][0]
    assert A1[shared].sum() == 10


# ---------------------------------------------------------------------------
# 5. Batching (block-diagonal operators, batch vectors, n2 = 0 graphs)
# ---------------------------------------------------------------------------
def make_batch(graphs):
    cxs = []
    for i, (edges, n) in enumerate(graphs):
        ei = pyg_edge_index(edges)
        cx = lift_graph(ei, n, edge_attr=np.ones((ei.shape[1], 2)) * i)
        cx["x"] = np.full((n, 3), float(i), dtype=np.float32)
        cx["y"] = np.array([float(i)], dtype=np.float32)
        cxs.append(cx)
    return cxs, collate_complexes(cxs)


def test_collate_block_diagonal():
    graphs = [PATH, NAPHTHALENE, STAR, SQUARE_DIAG]
    cxs, b = make_batch(graphs)
    N0, N1, N2 = (sum(cx["n%d" % k] for cx in cxs) for k in range(3))
    assert (b["n0"], b["n1"], b["n2"]) == (N0, N1, N2)
    assert b["x"].shape == (N0, 3) and b["edge_attr"].shape == (N1, 2) and b["y"].shape == (4, 1)
    assert b["edge_index"].shape == (2, 2 * N1) and b["edge_attr_dir"].shape == (2 * N1, 2)
    # batch vectors
    assert b["batch_0"].tolist() == sum([[i] * cx["n0"] for i, cx in enumerate(cxs)], [])
    assert b["batch_2"].tolist() == [1, 1, 3, 3]
    # block-diagonal operators: shapes, B1 B2 = 0, and equality with the per-graph blocks
    for name, (rd, cd) in OPERATOR_DIMS.items():
        M = b[name].to_dense().numpy()
        assert M.shape == ((N0, N1, N2)[rd], (N0, N1, N2)[cd])
        blocks = [dense(cx, name) for cx in cxs]
        r0 = c0 = 0
        for blk in blocks:
            assert np.allclose(M[r0:r0 + blk.shape[0], c0:c0 + blk.shape[1]], blk)
            r0, c0 = r0 + blk.shape[0], c0 + blk.shape[1]
        assert np.abs(M).sum() == pytest.approx(sum(np.abs(blk).sum() for blk in blocks))
    BB = torch.sparse.mm(b["B1"], b["B2"].to_dense())
    assert BB.abs().max().item() == 0
    # unsigned versions
    assert (b["B1_abs"].to_dense() == b["B1"].to_dense().abs()).all()
    # no message can cross graphs: every edge connects nodes of the same graph
    src, dst = b["edge_index"]
    assert (b["batch_0"][src] == b["batch_0"][dst]).all()


def test_batch_of_acyclic_graphs_only():
    """All graphs acyclic -> B2 is (N1, 0); sparse matmuls & pooling must not crash."""
    from torch_geometric.utils import scatter
    cxs, b = make_batch([PATH, STAR, ([], 1)])
    d = 8
    assert b["n2"] == 0 and tuple(b["B2"].shape) == (b["n1"], 0)
    H2 = torch.zeros(0, d)  # [N2=0, d]
    H1 = torch.randn(b["n1"], d)  # [N1, d]
    up = torch.sparse.mm(b["B2_abs"], H2)  # |B2| H2 : [N1, d]  (all zeros)
    down = torch.sparse.mm(b["B2_abs"].t(), H1)  # |B2|^T H1 : [0, d]
    assert up.shape == (b["n1"], d) and torch.all(up == 0)
    assert down.shape == (0, d)
    pooled = scatter(H2, b["batch_2"], dim=0, dim_size=b["num_graphs"], reduce="sum")
    assert pooled.shape == (3, d) and torch.all(pooled == 0)


def test_pooling_over_rings_gives_zeros_for_acyclic_graphs():
    from torch_geometric.utils import scatter
    cxs, b = make_batch([PATH, NAPHTHALENE, STAR])
    H2 = torch.ones(b["n2"], 4)
    for reduce in ("sum", "mean"):
        pooled = scatter(H2, b["batch_2"], dim=0, dim_size=b["num_graphs"], reduce=reduce)
        assert pooled.shape == (3, 4)
        assert torch.all(pooled[0] == 0) and torch.all(pooled[2] == 0)
        assert torch.all(pooled[1] == (2 if reduce == "sum" else 1))


def test_gradients_flow_through_sparse_ops():
    cxs, b = make_batch([NAPHTHALENE, PATH])
    H1 = torch.randn(b["n1"], 5, requires_grad=True)
    out = torch.sparse.mm(b["B2_abs"].t(), H1).sum() + torch.sparse.mm(b["A1"], H1).sum()
    out.backward()
    assert H1.grad is not None and torch.isfinite(H1.grad).all()
