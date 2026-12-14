"""Mutation-centered graph encoding and residual gating."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv
from torch_geometric.utils import softmax as pyg_softmax
from torch.nn import Sequential, Linear, ReLU


def build_local_mask(edge_index, mut_idx, num_nodes, k_hops=2):
    """
    BFS over the **undirected** protein contact graph to find all nodes within
    k hops of the mutation site.

    The graph is treated as undirected: for every directed edge (s→d) in
    edge_index we also traverse (d→s), so the neighbourhood is symmetric and
    independent of edge orientation in the stored contact map.

    Args:
        edge_index : [2, E] LongTensor or None
        mut_idx    : int, 0-based residue index of the mutation site
        num_nodes  : int, total number of residues in the graph
        k_hops     : int, BFS radius

    Returns:
        [num_nodes] BoolTensor, True for nodes in the k-hop neighbourhood
    """
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    if mut_idx < 0 or mut_idx >= num_nodes:
        return mask

    mask[mut_idx] = True
    if edge_index is None or edge_index.numel() == 0:
        return mask

    # Build undirected adjacency list (both directions)
    adj = [[] for _ in range(num_nodes)]
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if 0 <= s < num_nodes and 0 <= d < num_nodes:
            adj[s].append(d)
            adj[d].append(s)   # explicit undirected expansion

    visited = {mut_idx}
    frontier = [mut_idx]
    for _ in range(k_hops):
        next_frontier = []
        for node in frontier:
            for nbr in adj[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    next_frontier.append(nbr)
        frontier = next_frontier
        if not frontier:
            break

    for node in visited:
        mask[node] = True
    return mask


def _make_gin_block(in_dim: int, hidden_dim: int):
    """Return a 2-layer GIN + two LayerNorms."""
    nn1 = Sequential(Linear(in_dim, hidden_dim), ReLU(), Linear(hidden_dim, hidden_dim))
    conv1 = GINConv(nn1)
    ln1 = nn.LayerNorm(hidden_dim)
    nn2 = Sequential(Linear(hidden_dim, hidden_dim), ReLU(), Linear(hidden_dim, hidden_dim))
    conv2 = GINConv(nn2)
    ln2 = nn.LayerNorm(hidden_dim)
    return conv1, ln1, conv2, ln2


class MutLocalBranch(nn.Module):
    """Encode the local residue graph with two GIN layers and attention pooling."""
    def __init__(self, in_dim=512, hidden_dim=256, out_dim=256):
        super().__init__()
        self.out_dim = out_dim
        self.conv1, self.ln1, self.conv2, self.ln2 = _make_gin_block(in_dim, hidden_dim)
        self.pool_gate = nn.Linear(hidden_dim, 1)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.no_mut_token = nn.Parameter(torch.zeros(out_dim))
        nn.init.normal_(self.no_mut_token, std=0.02)

    def _pool_local(self, x, edge_index, local_mask, batch, num_graphs, device):
        """Extract local subgraph, run GIN, gated-attention pool. Returns pooled [B, hidden]."""
        no_mut = self.no_mut_token.unsqueeze(0).expand(num_graphs, -1)
        if not local_mask.any():
            return no_mut, torch.zeros(num_graphs, dtype=torch.bool, device=device)

        local_idx = local_mask.nonzero(as_tuple=True)[0]
        local_x = x[local_idx]
        local_batch = batch[local_idx]

        node_remap = torch.full((x.size(0),), -1, dtype=torch.long, device=device)
        node_remap[local_idx] = torch.arange(len(local_idx), device=device)

        src, dst = edge_index[0], edge_index[1]
        edge_keep = local_mask[src] & local_mask[dst]
        if edge_keep.any():
            local_edges = torch.stack(
                [node_remap[src[edge_keep]], node_remap[dst[edge_keep]]], dim=0
            )
        else:
            local_edges = torch.zeros(2, 0, dtype=torch.long, device=device)

        h = F.relu(self.conv1(local_x, local_edges))
        h = self.ln1(h)
        h = h + F.relu(self.conv2(h, local_edges))
        h = self.ln2(h)

        gate = self.pool_gate(h).squeeze(-1)
        gate = pyg_softmax(gate, local_batch, num_nodes=num_graphs)
        weighted = h * gate.unsqueeze(-1)

        pooled = torch.zeros(num_graphs, h.size(-1), device=device)
        pooled.scatter_add_(0, local_batch.unsqueeze(-1).expand_as(weighted), weighted)
        pooled = self.out_proj(pooled)

        has_local = torch.zeros(num_graphs, dtype=torch.bool, device=device)
        has_local[local_batch.unique()] = True

        out = torch.where(has_local.unsqueeze(-1), pooled, no_mut)
        return out, has_local

    def forward(self, x, edge_index, local_mask, batch, num_graphs):
        """
        Args:
            x          : [N, in_dim]  protein node features
            edge_index : [2, E]       protein graph edges
            local_mask : [N]          bool, True for k-hop neighbourhood nodes
            batch      : [N]          graph-membership vector
            num_graphs : int

        Returns:
            [num_graphs, out_dim]  local structural embedding per graph
        """
        device = x.device
        out, _ = self._pool_local(x, edge_index, local_mask, batch, num_graphs, device)
        return out


class MutCondGating(nn.Module):
    """Predict bounded residuals for the protein sequence and graph branches."""
    def __init__(self, local_dim: int, hidden_dim: int, scale: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(local_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.scale = scale
        # Start with identity modulation.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, local_emb: torch.Tensor):
        """
        Args:
            local_emb : [B, local_dim]

        Returns:
            delta_seq   : [B, hidden_dim]  per-dim modulation delta for protein_out
            delta_graph : [B, hidden_dim]  per-dim modulation delta for gcn_g_featp

        Applied in main_warm.py as:
            protein_out * (1 + delta_seq  * mut_mask)
            gcn_g_featp * (1 + delta_graph * mut_mask)
        where mut_mask=0 for WT, 1 for mutant → strict identity for WT samples.
        """
        h = F.relu(self.fc1(local_emb))
        h = self.ln(h)
        # tanh keeps corrections bounded in [-scale, +scale]; zero-init makes
        # them start at 0 and grow only as mutation patterns are learned.
        deltas = torch.tanh(self.fc2(h)) * self.scale
        delta_seq, delta_graph = deltas.chunk(2, dim=-1)
        return delta_seq, delta_graph
