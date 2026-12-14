"""
Graph -> 2-dimensional cell complex lifting, sparse topological operators, batching.

Pipeline for ONE graph G = (V, E)  (see `lift_graph`)
----------------------------------------------------
1. Deduplicate PyG's directed edge list into canonical undirected 1-cells
   e = (u, v) with u < v.                                   -> n_1 = |E_undirected|
2. List the induced (chordless) cycles of length 3..max_ring with networkx and
   attach a 2-cell (a "disk") to each of them (CWN "k-IC" lifting).   -> n_2
3. Build the signed incidence (boundary) matrices
       B_1 in R^{n_0 x n_1}   (vertices x edges)
       B_2 in R^{n_1 x n_2}   (edges    x rings)
   and verify the fundamental property  B_1 B_2 = 0  ("the boundary of a
   boundary is empty"; in vector-calculus language: curl(grad f) = 0).
4. Build the Hodge Laplacians
       L_0 = B_1 B_1^T                    (graph Laplacian D - A)
       L_1 = B_1^T B_1 + B_2 B_2^T        (lower + upper Hodge Laplacian on edges)
       L_2 = B_2^T B_2
   and the unsigned "upper adjacencies" used by CINLite:
       A_0  = |B_1||B_1|^T - diag(...)    (vertex adjacency: two atoms share a bond)
       A_1u = |B_2||B_2|^T - diag(...)    (edge adjacency:   two bonds share a ring)

All operators are stored in COO form (index [2, nnz], value [nnz]) as numpy
arrays, so a lifted dataset can be cached to disk once and re-used.

Batching (see `collate_complexes`)
----------------------------------
A mini-batch of complexes is one big disjoint complex: every operator becomes a
block-diagonal sparse matrix, obtained by shifting the row/column indices of each
graph's operator by the number of cells of the previous graphs.  Index vectors
batch_0 / batch_1 / batch_2 map each cell to its graph (used for pooling).

Sign / orientation conventions (Lim, "Hodge Laplacians on Graphs", 2020)
------------------------------------------------------------------------
* edge e = (u, v), u < v, is oriented u -> v (tail u, head v):
      (B_1)_{u,e} = -1,  (B_1)_{v,e} = +1          so  B_1^T f = grad f, (grad f)(e) = f(v) - f(u)
* ring c = (v_0, v_1, ..., v_{L-1}) is oriented along that vertex order; its
  boundary walks v_0 -> v_1 -> ... -> v_{L-1} -> v_0. For the step a -> b:
      (B_2)_{e,c} = +1 if a < b (walk agrees with e's orientation), else -1.
"""
import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

# Operators stored for every complex, with the cell dimension of their rows/cols.
# Used by `collate_complexes` to know which offsets to add when building the
# block-diagonal batch matrices, e.g. B2 maps 2-cells (cols) to 1-cells (rows).
OPERATOR_DIMS = {
    "B1": (0, 1),  # [n0, n1] signed vertex-edge incidence
    "B2": (1, 2),  # [n1, n2] signed edge-ring incidence
    "L0": (0, 0),  # [n0, n0] Hodge Laplacian on vertices
    "L1": (1, 1),  # [n1, n1] Hodge Laplacian on edges
    "L2": (2, 2),  # [n2, n2] Hodge Laplacian on rings
    "A0": (0, 0),  # [n0, n0] unsigned vertex adjacency (upper adjacency of 0-cells)
    "A1": (1, 1),  # [n1, n1] unsigned edge adjacency through rings (upper adj. of 1-cells)
}


# ----------------------------------------------------------------------------
# 1. Edge deduplication
# ----------------------------------------------------------------------------
def canonical_edges(edge_index, edge_attr=None):
    """
    Turn PyG's directed edge list into canonical undirected 1-cells.

    PyG stores every undirected bond twice, as (u, v) and (v, u). We map both to
    (min(u,v), max(u,v)), drop duplicates and self-loops, and sort the result
    lexicographically, so the 1-cell numbering is deterministic.

    Args:
        edge_index: int array [2, E_directed]
        edge_attr:  optional array [E_directed, ...] (bond features)
    Returns:
        edges:     int64 array [n1, 2], edges[e] = (u, v) with u < v
        attr_und:  array [n1, ...] (attribute of the first occurrence) or None
    """
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    u = np.minimum(ei[0], ei[1])  # [E_directed]
    v = np.maximum(ei[0], ei[1])  # [E_directed]
    keep = u != v  # self-loops are not 1-cells of a (regular) cell complex
    u, v, src_idx = u[keep], v[keep], np.nonzero(keep)[0]

    # Unique pairs, sorted by (u, v); `first` = index of the first occurrence.
    pairs = np.stack([u, v], axis=1)  # [E_kept, 2]
    edges, first = np.unique(pairs, axis=0, return_index=True)
    edges = edges.reshape(-1, 2).astype(np.int64)  # [n1, 2]  (also handles E = 0)

    attr_und = None
    if edge_attr is not None:
        attr_und = np.asarray(edge_attr)[src_idx[first]]  # [n1, ...]
    return edges, attr_und


# ----------------------------------------------------------------------------
# 2. Ring (2-cell) extraction
# ----------------------------------------------------------------------------
def canonical_ring(cycle):
    """
    Canonical orientation of a ring given as a cyclic vertex sequence.

    Rotate so the smallest vertex comes first, then pick the direction in which
    the second vertex is smaller than the last one. Example: (5, 2, 9, 7) ->
    (2, 5, 7, 9) and (2, 9, 7, 5) -> (2, 5, 7, 9). Two listings of the same
    ring therefore always give the same tuple.
    """
    c = list(cycle)
    i = c.index(min(c))
    c = c[i:] + c[:i]  # rotate: smallest vertex first
    if c[-1] < c[1]:  # reverse direction, keep the first vertex
        c = [c[0]] + c[1:][::-1]
    return tuple(int(x) for x in c)


def extract_rings(num_nodes, edges, max_ring=6):
    """
    List the induced (chordless) cycles of length 3..max_ring. They become the 2-cells.

    Chordless means no edge connects two non-consecutive vertices of the cycle,
    which is exactly the notion of a chemical ring. We use
    `nx.chordless_cycles` rather than `nx.cycle_basis`: a cycle basis depends on
    the node numbering (it is not permutation invariant) and may contain
    non-chordless cycles, e.g. the perimeter of naphthalene.

    Returns:
        rings: sorted list of canonical vertex tuples (sorted by length, then
               lexicographically, so the numbering is deterministic)
    """
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(map(tuple, edges))
    rings = {
        canonical_ring(c)
        for c in nx.chordless_cycles(G, length_bound=max_ring)
        if len(c) >= 3  # length 1/2 "cycles" only exist in multigraphs
    }
    return sorted(rings, key=lambda r: (len(r), r))


# ----------------------------------------------------------------------------
# 3. Incidence (boundary) matrices
# ----------------------------------------------------------------------------
def build_B1(num_nodes, edges):
    """
    Signed vertex-edge incidence matrix  B_1 in R^{n0 x n1}.

        (B_1)_{v,e} = -1 if v is the tail of e,  +1 if v is the head,  0 otherwise.

    Column e has exactly two non-zeros (-1 at u, +1 at v), so B_1^T f = grad f.
    """
    n1 = edges.shape[0]
    e_ids = np.arange(n1)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])  # tails, then heads  [2*n1]
    cols = np.concatenate([e_ids, e_ids])  # [2*n1]
    vals = np.concatenate([-np.ones(n1), np.ones(n1)])  # -1 tail, +1 head
    return sp.csr_matrix((vals, (rows, cols)), shape=(num_nodes, n1))


def build_B2(edges, rings):
    """
    Signed edge-ring incidence matrix  B_2 in R^{n1 x n2}.

    For ring c = (v_0, ..., v_{L-1}) walk the boundary v_i -> v_{i+1} (indices mod L):
        (B_2)_{e,c} = +1 if the walk agrees with e's orientation (v_i < v_{i+1})
                      -1 otherwise.
    Then B_1 B_2 = 0: every vertex on the ring is entered once (+1) and left
    once (-1), so the contributions cancel.

    When there are no rings (n2 = 0) this is an empty matrix of shape (n1, 0).
    """
    n1 = edges.shape[0]
    edge_id = {(int(u), int(v)): e for e, (u, v) in enumerate(edges)}
    rows, cols, vals = [], [], []
    for c_id, ring in enumerate(rings):
        L = len(ring)
        for i in range(L):
            a, b = ring[i], ring[(i + 1) % L]
            rows.append(edge_id[(min(a, b), max(a, b))])  # the 1-cell on the boundary
            cols.append(c_id)
            vals.append(1.0 if a < b else -1.0)  # orientation agreement
    return sp.csr_matrix((vals, (rows, cols)), shape=(n1, len(rings)))


# ----------------------------------------------------------------------------
# 4. Hodge Laplacians & upper adjacencies
# ----------------------------------------------------------------------------
def hodge_laplacians(B1, B2):
    """
    Hodge Laplacians of a 2-dimensional cell complex.

        L_0 = B_1 B_1^T                  [n0, n0]  = D - A (classic graph Laplacian)
        L_1 = B_1^T B_1 + B_2 B_2^T      [n1, n1]  (down part: edges sharing a vertex;
                                                    up part:   edges sharing a ring)
        L_2 = B_2^T B_2                  [n2, n2]  (rings sharing an edge)

    By Hodge theory, dim ker L_k = beta_k (k-th Betti number): beta_0 = number of
    connected components, beta_1 = number of independent cycles NOT filled by a 2-cell.
    """
    L0 = (B1 @ B1.T).tocsr()
    L1 = (B1.T @ B1 + B2 @ B2.T).tocsr()
    L2 = (B2.T @ B2).tocsr()
    return L0, L1, L2


def upper_adjacency(B):
    """
    Unsigned upper adjacency  A = |B||B|^T with the diagonal removed.

    A[i, j] = number of higher-dimensional cells that i and j both lie on, e.g.
    B = B_1 gives the vertex adjacency matrix (two atoms share one bond), and
    B = B_2 gives "two bonds share k rings".
    """
    absB = abs(B)
    A = (absB @ absB.T).tolil()
    A.setdiag(0)
    A = A.tocsr()
    A.eliminate_zeros()
    return A


def to_coo_arrays(M):
    """scipy sparse -> (index int64 [2, nnz], value float32 [nnz]); explicit zeros removed."""
    M = sp.coo_matrix(M)
    M.eliminate_zeros()
    index = np.stack([M.row, M.col]).astype(np.int64)  # [2, nnz]
    return index, M.data.astype(np.float32)


def from_coo_arrays(index, value, shape):
    """(index, value, shape) -> scipy csr matrix (inverse of `to_coo_arrays`)."""
    index = np.asarray(index)
    return sp.csr_matrix((np.asarray(value, dtype=np.float64), (index[0], index[1])), shape=shape)


# ----------------------------------------------------------------------------
# 5. Full lifting of one graph
# ----------------------------------------------------------------------------
def lift_graph(edge_index, num_nodes, edge_attr=None, max_ring=6, check=True):
    """
    Lift a graph to a 2-dimensional cell complex and precompute all operators.

    Args:
        edge_index: int array [2, E_directed] (PyG format, both directions)
        num_nodes:  n0
        edge_attr:  optional bond features [E_directed, ...]
        max_ring:   largest ring length that becomes a 2-cell
        check:      assert the boundary property B1 @ B2 == 0

    Returns a dict (numpy only; cached to disk by `dataset.py`):
        n0, n1, n2         : number of 0/1/2-cells
        edges              : [n1, 2] canonical undirected edges (u < v)
        edge_attr          : [n1, ...] bond features of the undirected edges (or None)
        ring_size          : [n2] length of each ring (3..max_ring)
        rings              : list of n2 canonical vertex tuples
        <OP>_index, <OP>_value for OP in OPERATOR_DIMS (COO form of B1, B2, L0, L1, L2, A0, A1)
    """
    edges, attr_und = canonical_edges(edge_index, edge_attr)  # [n1, 2]
    rings = extract_rings(num_nodes, edges, max_ring)  # n2 tuples

    B1 = build_B1(num_nodes, edges)  # [n0, n1]
    B2 = build_B2(edges, rings)  # [n1, n2]
    if check:
        # Fundamental topological sanity check: the boundary of a boundary is 0.
        BB = B1 @ B2  # [n0, n2]
        assert BB.nnz == 0 or np.max(np.abs(BB.toarray())) == 0, "B1 @ B2 != 0"

    L0, L1, L2 = hodge_laplacians(B1, B2)
    ops = {"B1": B1, "B2": B2, "L0": L0, "L1": L1, "L2": L2,
           "A0": upper_adjacency(B1), "A1": upper_adjacency(B2)}

    cx = {
        "n0": int(num_nodes),
        "n1": int(edges.shape[0]),
        "n2": len(rings),
        "edges": edges,
        "edge_attr": attr_und,
        "ring_size": np.array([len(r) for r in rings], dtype=np.int64),
        "rings": rings,
    }
    for name, M in ops.items():
        cx[name + "_index"], cx[name + "_value"] = to_coo_arrays(M)
    return cx


def operator(cx, name):
    """Rebuild one cached operator of a single complex as a scipy matrix (for tests/analysis)."""
    rdim, cdim = OPERATOR_DIMS[name]
    shape = (cx["n%d" % rdim], cx["n%d" % cdim])
    return from_coo_arrays(cx[name + "_index"], cx[name + "_value"], shape)


# ----------------------------------------------------------------------------
# 6. Batching disjoint complexes
# ----------------------------------------------------------------------------
def _cat_or_none(arrays):
    """Concatenate a list of feature arrays along dim 0 (None if they are missing)."""
    if arrays[0] is None:
        return None
    return torch.cat([torch.as_tensor(np.asarray(a)) for a in arrays], dim=0)


def collate_complexes(complexes):
    """
    Merge a list of lifted complexes into one block-diagonal "batch complex".

    Each complex is a dict from `lift_graph`, optionally with extra keys
    `x` (node features [n0, ...]) and `y` (target). Graph i's cells are shifted by
    the cumulative cell counts of graphs 0..i-1:
        off_k[i] = sum_{j < i} n_k[j]          (k = 0, 1, 2)
    and operator entry (r, c) of graph i, with OPERATOR_DIMS (rd, cd), moves to
    (r + off_rd[i], c + off_cd[i]). The result is block-diagonal, so no
    message can cross from one molecule to another.

    Returns a dict of torch tensors:
        x [N0, ...], edge_attr [N1, ...], y [B, ...], ring_size [N2]
        edges [N1, 2]          global canonical edges (u < v)
        edge_index [2, 2*N1]   both directions (for GCN / GIN; edge e and e+N1 are
                               the two directions of the same bond)
        edge_attr_dir          [2*N1, ...] bond features matching edge_index
        batch_0 [N0], batch_1 [N1], batch_2 [N2]   cell -> graph index
        B1, B2, L0, L1, L2, A0, A1 : torch.sparse_coo tensors (signed / as cached)
        B1_abs, B2_abs             : unsigned incidences |B1|, |B2|
        num_graphs, n0, n1, n2     : ints (batch totals)
    """
    B = len(complexes)
    counts = np.array([[cx["n0"], cx["n1"], cx["n2"]] for cx in complexes], dtype=np.int64)  # [B, 3]
    offsets = np.vstack([np.zeros((1, 3), dtype=np.int64), np.cumsum(counts, axis=0)[:-1]])  # [B, 3]
    N0, N1, N2 = (int(t) for t in counts.sum(axis=0))
    graph_ids = torch.arange(B)

    out = {"num_graphs": B, "n0": N0, "n1": N1, "n2": N2}

    # --- cell -> graph assignment vectors (used for pooling) ---------------
    for k in range(3):
        out["batch_%d" % k] = torch.repeat_interleave(graph_ids, torch.as_tensor(counts[:, k]))  # [N_k]

    # --- canonical edges with node offsets: [N1, 2] ------------------------
    out["edges"] = torch.cat([torch.as_tensor(cx["edges"]) + int(offsets[i, 0])
                              for i, cx in enumerate(complexes)], dim=0).long().reshape(-1, 2)
    # Directed edge list for standard GNNs: (u -> v) for all edges, then (v -> u).
    out["edge_index"] = torch.cat([out["edges"].t(), out["edges"].flip(1).t()], dim=1)  # [2, 2*N1]

    # --- features ------------------------------------------------------------
    out["edge_attr"] = _cat_or_none([cx["edge_attr"] for cx in complexes])  # [N1, ...]
    if out["edge_attr"] is not None:
        out["edge_attr_dir"] = torch.cat([out["edge_attr"], out["edge_attr"]], dim=0)  # [2*N1, ...]
    out["ring_size"] = torch.cat([torch.as_tensor(cx["ring_size"]) for cx in complexes]).long()  # [N2]
    if "x" in complexes[0]:
        out["x"] = _cat_or_none([cx["x"] for cx in complexes])  # [N0, ...]
    if "y" in complexes[0]:
        out["y"] = _cat_or_none([np.asarray(cx["y"]).reshape(1, -1) for cx in complexes])  # [B, t]

    # --- block-diagonal sparse operators -----------------------------------
    sizes = (N0, N1, N2)
    for name, (rd, cd) in OPERATOR_DIMS.items():
        idx = [torch.as_tensor(cx[name + "_index"]).reshape(2, -1)
               + torch.tensor([[offsets[i, rd]], [offsets[i, cd]]])
               for i, cx in enumerate(complexes)]
        val = [torch.as_tensor(cx[name + "_value"]).float() for cx in complexes]
        index, value = torch.cat(idx, dim=1).long(), torch.cat(val)  # [2, nnz], [nnz]
        shape = (sizes[rd], sizes[cd])
        out[name] = torch.sparse_coo_tensor(index, value, shape, check_invariants=False).coalesce()
        if name in ("B1", "B2"):
            # Unsigned incidences |B_k| are used for (orientation-free) message passing.
            out[name + "_abs"] = torch.sparse_coo_tensor(index, value.abs(), shape, check_invariants=False).coalesce()
    return out
