"""Sequence attention and the shared graph encoder architecture."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pool import GraphPool
from torch.nn.parameter import Parameter
from torch_geometric.nn import GINConv


class SpatialGroupEnhance_for_1D(nn.Module):
    def __init__(self, groups=32):
        super(SpatialGroupEnhance_for_1D, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.weight = Parameter(torch.zeros(1, groups, 1))
        self.bias = Parameter(torch.ones(1, groups, 1))
        self.sig = nn.Sigmoid()

    def forward(self, x):  # (b, c, h)
        b, c, h = x.size()
        x = x.view(b * self.groups, -1, h)
        xn = x * self.avg_pool(x)
        xn = xn.sum(dim=1, keepdim=True)
        t = xn.view(b * self.groups, -1)
        t = t - t.mean(dim=1, keepdim=True)
        std = t.std(dim=1, keepdim=True) + 1e-5
        t = t / std
        t = t.view(b, self.groups, h)
        t = t * self.weight + self.bias
        t = t.view(b * self.groups, 1, h)
        x = x * self.sig(t)
        x = x.view(b, c, h)
        return x


class LinkAttention(nn.Module):
    def __init__(self, input_dim, n_heads):
        super(LinkAttention, self).__init__()
        self.query = nn.Linear(input_dim, n_heads)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, masks):
        query = self.query(x).transpose(1, 2)  # (B,heads,seq_len)
        value = x  # (B,seq_len,hidden_dim)

        minus_inf = -9e15 * torch.ones_like(query)  # (B,heads,seq_len)
        e = torch.where(masks > 0.5, query, minus_inf)  # (B,heads,seq_len)
        a = self.softmax(e)  # (B,heads,seq_len)

        out = torch.matmul(
            a, value
        )  # (B,heads,seq_len) * (B,seq_len,hidden_dim) = (B,heads,hidden_dim)
        # Keep batch dimension even when B==1.
        out = torch.mean(out, dim=1)  # (B,hidden_dim)
        return out


class GraphEncoder(nn.Module):
    """Drug and protein encoders have independent weights and identical topology."""

    def __init__(self):
        super().__init__()
        self.drop1 = nn.Dropout(p=0.2)
        self.gin = nn.ModuleList(
            [
                GINConv(nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512)))
                for _ in range(3)
            ]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(512) for _ in self.gin])
        self.pool = GraphPool()

    def forward(self, x, data):
        edges = data.edge_index.long()
        x = self.drop1(x)
        for i, (conv, norm) in enumerate(zip(self.gin, self.norms)):
            update = F.relu(conv(x, edges))
            x = norm(x + update if i else update)
        return self.pool(x, data.batch, edges)


class CAN_Layer(nn.Module):
    def __init__(self, hidden_dim, heads=4):
        super().__init__()
        self.heads = heads
        self.width = hidden_dim // heads

        self.query_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value_p = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.query_d = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_d = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value_d = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def alpha_logits(self, logits, mask_row, mask_col, inf=1e6):
        valid_row = mask_row[:, :, None, None]
        valid_pair = valid_row & mask_col[:, None, :, None]
        logits = torch.where(valid_pair, logits, logits - inf)
        alpha = torch.softmax(logits, dim=2)
        return torch.where(valid_row, alpha, torch.zeros_like(alpha))

    def project(self, layer, x):
        return layer(x).reshape(*x.shape[:2], self.heads, self.width)

    def forward(self, protein, drug, mask_prot, mask_drug):
        query_prot = self.project(self.query_p, protein)
        key_prot = self.project(self.key_p, protein)
        value_prot = self.project(self.value_p, protein)
        query_drug = self.project(self.query_d, drug)
        key_drug = self.project(self.key_d, drug)
        value_drug = self.project(self.value_d, drug)
        # Compute attention scores
        logits_pd = torch.einsum("blhd, bkhd->blkh", query_prot, key_drug)
        logits_dp = torch.einsum("blhd, bkhd->blkh", query_drug, key_prot)

        alpha_pd = self.alpha_logits(logits_pd, mask_prot, mask_drug)
        alpha_dp = self.alpha_logits(logits_dp, mask_drug, mask_prot)

        prot = torch.einsum("blkh, bkhd->blhd", alpha_pd, value_drug).flatten(-2)
        drug = torch.einsum("blkh, bkhd->blhd", alpha_dp, value_prot).flatten(-2)
        return prot, drug
