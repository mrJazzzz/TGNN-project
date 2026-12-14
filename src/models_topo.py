"""
CINLite: a compact Cellular Isomorphism Network (after Bodnar et al., NeurIPS 2021)
written with plain sparse matrix multiplications.

Cells of the lifted molecule
    0-cells = atoms (N0),  1-cells = bonds (N1),  2-cells = rings (N2).
Operators (block-diagonal over the mini-batch, see lifting.collate_complexes)
    |B1| [N0, N1]  atom-bond incidence (unsigned)
    |B2| [N1, N2]  bond-ring incidence (unsigned)
    A0   [N0, N0]  = |B1||B1|^T - diag   atom adjacency (two atoms share a bond)
    A1   [N1, N1]  = |B2||B2|^T - diag   bond adjacency through rings (two bonds share a ring)
    L0   [N0, N0]  = B1 B1^T             Hodge (graph) Laplacian, optional diffusion

One CINLite layer (GIN-style sum aggregation, then an MLP):
    0-cells:  H0' = MLP0( (1+eps0) H0 + A0 H0 + |B1| H1  [+ W_L L0 H0] )
              self + upper (neighbouring atoms) + co-boundary (incident bonds)
    1-cells:  H1' = MLP1( (1+eps1) H1 + |B1|^T H0 + A1 H1 + |B2| H2 )
              self + boundary (2 atoms) + upper (bonds in the same ring) + co-boundary (rings)
    2-cells:  H2' = MLP2( (1+eps2) H2 + |B2|^T H1 )
              self + boundary (bonds of the ring)

The original CIN uses boundary + upper messages; the spec asked for boundary +
co-boundary messages. CINLite uses all of them (the upper messages give atoms a
1-hop receptive field per layer, like GIN). Every term is a sparse @ dense
product with a [N_k, d] feature matrix.

Ablation `CINLiteNo2Cells`: no 2-cells at all (no H2, no A1, no |B2| terms), so
it is a 0/1-cell network that also updates bond representations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from .models_graph import FeatureEncoder, readout_mlp


def spmm(A, H):
    """Sparse [n, m] @ dense [m, d] -> dense [n, d] (works for n=0 or m=0)."""
    return torch.sparse.mm(A, H)


class SafeBatchNorm1d(nn.BatchNorm1d):
    """
    BatchNorm1d that does not crash on mini-batches with <= 1 rows.

    BatchNorm cannot estimate a variance from a single sample. This happens for
    2-cells, e.g. a MUTAG batch with only one ring. In that case we normalise with
    the running statistics, as in eval mode.
    """

    def forward(self, x):
        if self.training and x.size(0) <= 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                training=False, eps=self.eps)
        return super().forward(x)


def cell_mlp(d):
    """2-layer update MLP with BatchNorm, as in GIN / CIN: [n, d] -> [n, d]."""
    return nn.Sequential(nn.Linear(d, d), SafeBatchNorm1d(d), nn.ReLU(),
                         nn.Linear(d, d), SafeBatchNorm1d(d), nn.ReLU())


class CINLiteLayer(nn.Module):
    """One round of cellular message passing over 0-, 1- (and 2-) cells."""

    def __init__(self, d, use_2cells=True, use_L0=False):
        super().__init__()
        self.use_2cells, self.use_L0 = use_2cells, use_L0
        # learnable eps (GIN): weight of the cell's own state vs. the sum of messages
        self.eps = nn.Parameter(torch.zeros(3))
        self.mlp0, self.mlp1 = cell_mlp(d), cell_mlp(d)
        if use_2cells:
            self.mlp2 = cell_mlp(d)
        if use_L0:
            self.lin_L0 = nn.Linear(d, d, bias=False)  # W_L for the Hodge diffusion term

    def forward(self, H0, H1, H2, b):
        # H0: [N0, d], H1: [N1, d], H2: [N2, d] (N2 may be 0)
        B1, B1t = b["B1_abs"], b["B1_abs_T"]  # [N0, N1], [N1, N0]

        # ---- 0-cells (atoms) --------------------------------------------------
        m0 = (1 + self.eps[0]) * H0  # self                          [N0, d]
        m0 = m0 + spmm(b["A0"], H0)  # upper: neighbouring atoms       [N0, N0]@[N0, d]
        m0 = m0 + spmm(B1, H1)  # co-boundary: incident bonds          [N0, N1]@[N1, d]
        if self.use_L0:
            m0 = m0 + self.lin_L0(spmm(b["L0"], H0))  # Hodge diffusion L0 H0 = (D - A) H0

        # ---- 1-cells (bonds) --------------------------------------------------
        m1 = (1 + self.eps[1]) * H1  # self                          [N1, d]
        m1 = m1 + spmm(B1t, H0)  # boundary: the 2 end atoms            [N1, N0]@[N0, d]
        if self.use_2cells:
            m1 = m1 + spmm(b["A1"], H1)  # upper: bonds in the same ring [N1, N1]@[N1, d]
            m1 = m1 + spmm(b["B2_abs"], H2)  # co-boundary: rings of the bond  [N1, N2]@[N2, d]

        # ---- 2-cells (rings) --------------------------------------------------
        if self.use_2cells and H2.size(0) > 0:
            m2 = (1 + self.eps[2]) * H2  # self                      [N2, d]
            m2 = m2 + spmm(b["B2_abs_T"], H1)  # boundary: bonds of the ring [N2, N1]@[N1, d]
            H2 = self.mlp2(m2)  # [N2, d]
        # (if N2 == 0 the empty H2 [0, d] is passed through unchanged)

        # All three updates use the OLD states (synchronous message passing).
        return self.mlp0(m0), self.mlp1(m1), H2


class CINLite(nn.Module):
    """
    Cellular message passing network on the ring-lifted molecule.

    Initial cell features (spec section 5.3):
        H0 = AtomEnc(x)                                             [N0, d]
        H1 = BondEnc(edge_attr) + |B1|^T H0                         [N1, d]  (bond + its 2 atoms)
        H2 = (|B2|^T H1) / ring_size + RingSizeEmb(ring_size)       [N2, d]  (mean of the bonds + size)
    Readout: pool each cell dimension separately (rings: zero vector for acyclic
    molecules), concatenate -> [B, 3d] -> 2-layer MLP -> [B].
    """

    def __init__(self, info, hidden_dim=64, num_layers=3, pool="sum", dropout=0.0, out_dim=1,
                 use_2cells=True, use_L0=False, max_ring=6):
        super().__init__()
        d = hidden_dim
        self.pool, self.use_2cells = pool, use_2cells
        self.atom_enc = FeatureEncoder(*info["node"], d)
        self.bond_enc = FeatureEncoder(*info["edge"], d)
        if use_2cells:
            # embedding of the ring length 3..max_ring == linear map of its one-hot code
            self.ring_size_emb = nn.Embedding(max_ring + 1, d)
        self.layers = nn.ModuleList([CINLiteLayer(d, use_2cells, use_L0) for _ in range(num_layers)])
        n_dims = 3 if use_2cells else 2
        self.readout = readout_mlp(n_dims * d, d, out_dim, dropout)

    def forward(self, b):
        # Transposed incidences are reused by every layer -> build them once per batch.
        b = dict(b)
        b["B1_abs_T"] = b["B1_abs"].t().coalesce()  # [N1, N0]
        B = b["num_graphs"]

        H0 = self.atom_enc(b["x"])  # [N0, d]
        H1 = self.bond_enc(b["edge_attr"]) + spmm(b["B1_abs_T"], H0)  # [N1, d]
        if self.use_2cells:
            b["B2_abs_T"] = b["B2_abs"].t().coalesce()  # [N2, N1]
            ring_size = b["ring_size"]  # [N2]
            H2 = spmm(b["B2_abs_T"], H1) / ring_size.clamp(min=1).unsqueeze(1).float()  # mean of bonds
            H2 = H2 + self.ring_size_emb(ring_size)  # [N2, d]
        else:
            H2 = H1.new_zeros(0, H1.size(1))  # no 2-cells in the ablation

        for layer in self.layers:
            H0, H1, H2 = layer(H0, H1, H2, b)

        # Per-dimension pooling. dim_size=B makes graphs without rings get a zero vector.
        pooled = [scatter(H0, b["batch_0"], dim=0, dim_size=B, reduce=self.pool),  # [B, d]
                  scatter(H1, b["batch_1"], dim=0, dim_size=B, reduce=self.pool)]  # [B, d]
        if self.use_2cells:
            pooled.append(scatter(H2, b["batch_2"], dim=0, dim_size=B, reduce=self.pool))  # [B, d]
        return self.readout(torch.cat(pooled, dim=1)).view(-1)  # [B, n_dims*d] -> [B]


class CINLiteNo2Cells(CINLite):
    """Ablation: identical to CINLite but without any 2-cell (ring) computation."""

    def __init__(self, info, **kwargs):
        kwargs["use_2cells"] = False
        super().__init__(info, **kwargs)
