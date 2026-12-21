"""Single graph readout equivalent to the final GMPool_G in legacy checkpoints."""

import math

import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_batch


class GraphPool(nn.Module):
    def __init__(self, width=512, heads=8):
        super().__init__()
        self.heads = heads
        self.lin1 = nn.Linear(width, width)
        self.lin2 = nn.Linear(width, 256)
        self.seed = nn.Parameter(torch.empty(1, 1, width))
        nn.init.xavier_uniform_(self.seed)
        self.fc_q = nn.Linear(width, width)
        self.layer_k = GCNConv(width, width)
        self.layer_v = GCNConv(width, width)
        self.ln0 = nn.LayerNorm(width)
        self.ln1 = nn.LayerNorm(width)
        self.fc_o = nn.Linear(width, width)

    def forward(self, x, batch, edge_index):
        # Both old stages read the same nodes. Only the last seed contributed.
        x = self.lin1(x)
        keys, valid = to_dense_batch(self.layer_k(x, edge_index), batch)
        values, _ = to_dense_batch(self.layer_v(x, edge_index), batch)
        size, _, width = keys.shape
        queries = self.fc_q(self.seed.repeat(size, 1, 1))

        def split(t):
            return torch.cat(t.split(width // self.heads, dim=2), dim=0)

        q, k, v = split(queries), split(keys), split(values)
        mask = (~valid).unsqueeze(1).to(x.dtype) * -1e9
        # Keep the original full-width scaling for numerical compatibility.
        scores = q.bmm(k.transpose(1, 2)) / math.sqrt(width)
        weights = torch.softmax(mask.repeat(self.heads, 1, 1) + scores, dim=-1)
        out = torch.cat((q + weights.bmm(v)).split(size, 0), dim=2)
        out = self.ln0(out)
        out = self.ln1(out + self.fc_o(out).relu())
        return self.lin2(out.squeeze(1))
