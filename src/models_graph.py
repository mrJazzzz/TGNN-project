"""
Standard GNN baselines: GCN and GIN (GINE variant, uses bond features).

Both consume a collated batch dict (see lifting.collate_complexes):
    x [N0] or [N0, F]               atom features
    edge_index [2, 2*N1]            both directions of every bond
    edge_attr_dir [2*N1] or [2*N1, F_e]   bond features per directed edge
    batch_0 [N0]                    node -> graph
and return one scalar per graph:  [B] (regression value or binary logit).
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GINEConv, global_add_pool, global_mean_pool


class FeatureEncoder(nn.Module):
    """
    Map raw atom / bond features to R^d.

    kind='embed'  (ZINC): integer type ids [N]     -> nn.Embedding(num, d) -> [N, d]
    kind='linear' (MUTAG): one-hot floats [N, num] -> nn.Linear(num, d)    -> [N, d]
    """

    def __init__(self, kind, num, d):
        super().__init__()
        self.kind = kind
        self.layer = nn.Embedding(num, d) if kind == "embed" else nn.Linear(num, d)

    def forward(self, x):
        if self.kind == "embed":
            return self.layer(x.long().view(-1))  # [N] -> [N, d]
        return self.layer(x.float())  # [N, num] -> [N, d]


def pool(h, batch, num_graphs, how):
    """Graph-level pooling of node embeddings h [N, d] -> [B, d]."""
    fn = global_add_pool if how == "sum" else global_mean_pool
    return fn(h, batch, size=num_graphs)


def readout_mlp(d_in, d, out_dim, dropout):
    """2-layer MLP readout: [B, d_in] -> [B, out_dim]."""
    return nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, out_dim))


class GCN(nn.Module):
    """
    GCN (Kipf & Welling, 2017):  H^{l+1} = ReLU(BN( D^{-1/2} (A + I) D^{-1/2} H^l W^l )).

    GCNConv takes no edge features, so bond types are ignored. This is a known
    weakness of the baseline and is reported in the results.
    """

    def __init__(self, info, hidden_dim=64, num_layers=3, pool="sum", dropout=0.0, out_dim=1):
        super().__init__()
        self.pool = pool
        self.atom_enc = FeatureEncoder(*info["node"], hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.readout = readout_mlp(hidden_dim, hidden_dim, out_dim, dropout)

    def forward(self, b):
        h = self.atom_enc(b["x"])  # [N0, d]
        for conv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(conv(h, b["edge_index"])))  # [N0, d]
        hg = pool(h, b["batch_0"], b["num_graphs"], self.pool)  # [B, d]
        return self.readout(hg).view(-1)  # [B]


class GIN(nn.Module):
    """
    GIN with edge features (GINE, Hu et al. 2020; GIN: Xu et al. 2019):

        h_v^{l+1} = ReLU(BN( MLP( (1 + eps) h_v + sum_{u in N(v)} ReLU(h_u + e_uv) ) ))

    with a 2-layer MLP per layer and a learnable eps (train_eps=True).
    """

    def __init__(self, info, hidden_dim=64, num_layers=3, pool="sum", dropout=0.0, out_dim=1):
        super().__init__()
        d = hidden_dim
        self.pool = pool
        self.atom_enc = FeatureEncoder(*info["node"], d)
        # one bond encoder per layer (as in OGB-style GINE); maps bond features -> [2*N1, d]
        self.bond_encs = nn.ModuleList([FeatureEncoder(*info["edge"], d) for _ in range(num_layers)])
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, d)),
                     train_eps=True)
            for _ in range(num_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(d) for _ in range(num_layers)])
        self.readout = readout_mlp(d, d, out_dim, dropout)

    def forward(self, b):
        h = self.atom_enc(b["x"])  # [N0, d]
        for conv, bn, enc in zip(self.convs, self.bns, self.bond_encs):
            e = enc(b["edge_attr_dir"])  # [2*N1, d]
            h = torch.relu(bn(conv(h, b["edge_index"], e)))  # [N0, d]
        hg = pool(h, b["batch_0"], b["num_graphs"], self.pool)  # [B, d]
        return self.readout(hg).view(-1)  # [B]
