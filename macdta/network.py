"""MAC-DTA model and strict migration of v1 state dictionaries."""

import math

import torch
import torch.nn.functional as F
from macdta_multisite import pool_centers_mean
from model import CAN_Layer, GraphEncoder, LinkAttention, SpatialGroupEnhance_for_1D
from mut_local import MutCondGating, MutLocalBranch, build_local_mask
from torch import nn


class KANLinear(nn.Module):
    """
    Single KAN layer with B-spline activations on each edge.
    Based on: KAN: Kolmogorov-Arnold Networks (Liu et al., ICLR 2025 Oral).
    Implemented from scratch; no external KAN library required.

    Architecture:
        output = scale_base * SiLU(x) @ base_weight.T
               + scale_spline * einsum('bin,oin->bo', B_splines(x), spline_weight)

    The base_activation residual (SiLU branch) provides a stable gradient path
    from the start of training, while the spline branch learns fine-grained
    nonlinear corrections as training progresses.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: tuple = (-1.0, 1.0),
    ):
        super().__init__()
        self.spline_order = spline_order
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.base_activation = nn.SiLU()

        # Extended grid: grid_size + 2*spline_order + 1 knots
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1).float() * h + grid_range[0]
        # grid: [in_features, grid_size + 2*spline_order + 1]
        self.register_buffer("grid", grid.unsqueeze(0).expand(in_features, -1).contiguous())
        self._grid_min = float(grid_range[0])
        self._grid_max = float(grid_range[1])

        n_basis = grid_size + spline_order  # number of basis functions per edge
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, n_basis))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        # Small noise init for spline weights: near-zero at start so the
        # linear (SiLU) branch dominates early training, exactly like a regular
        # Linear layer, and spline corrections grow only as needed.
        nn.init.normal_(
            self.spline_weight, 0.0, scale_noise / math.sqrt((grid_size + 1) * in_features)
        )

    def _b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis values via de Boor recurrence.
        x:       [B, in_features]  — already clamped to grid range
        returns: [B, in_features, grid_size + spline_order]
        """
        x = x.unsqueeze(-1)  # [B, in, 1]
        grid = self.grid.unsqueeze(0)  # [1, in, num_knots]

        # Order-0: piecewise constant indicator functions
        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).float()

        # de Boor recurrence for orders 1 … spline_order
        for k in range(1, self.spline_order + 1):
            denom_l = grid[:, :, k:-1] - grid[:, :, : -(k + 1)]
            denom_r = grid[:, :, k + 1 :] - grid[:, :, 1:-k]
            left = (x - grid[:, :, : -(k + 1)]) / (denom_l + 1e-8) * bases[:, :, :-1]
            right = (grid[:, :, k + 1 :] - x) / (denom_r + 1e-8) * bases[:, :, 1:]
            bases = left + right

        return bases.contiguous()  # [B, in, n_basis]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, in_features]  →  [B, out_features]"""
        # Clamp to grid range to prevent extrapolation blow-up
        x = x.clamp(self._grid_min, self._grid_max - 1e-5)

        # SiLU residual branch (always-active linear-like path)
        base_out = F.linear(self.base_activation(x), self.scale_base * self.base_weight)

        # Spline branch: learnable nonlinear activations on each edge
        splines = self._b_splines(x)  # [B, in, n_basis]
        spline_out = self.scale_spline * torch.einsum(
            "bin,oin->bo", splines, self.spline_weight
        )  # [B, out]

        return base_out + spline_out


class KANHead(nn.Module):
    """Normalize and clamp fused features to the spline grid before affinity prediction."""

    def __init__(self, in_features: int, grid_size: int = 5, spline_order: int = 3):
        super().__init__()
        self.input_norm = nn.LayerNorm(in_features)
        self.kan = KANLinear(
            in_features,
            1,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            grid_range=(-3.0, 3.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, in_features]  →  [B]"""
        x = self.input_norm(x)
        return self.kan(x).squeeze(-1)


# PMHGT with local branch
class PMHGT(nn.Module):
    def __init__(
        self,
        n_heads=8,
        use_local_branch=True,
        seq_mut_inject=True,
        graph_mut_inject=True,
        residual_gate_scale=0.1,
    ):
        super().__init__()
        embedding_dim, lstm_dim, hidden_dim, dropout_rate = 256, 128, 256, 0.2
        self.dropout = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        self.seq_mut_inject = seq_mut_inject
        self.graph_mut_inject = graph_mut_inject

        # SMILES
        self.smiles_embed = nn.Embedding(46, 256, padding_idx=0)
        self.smiles_input_fc = nn.Linear(256, lstm_dim)
        self.smiles_lstm = nn.LSTM(
            lstm_dim, lstm_dim, 2, batch_first=True, bidirectional=True, dropout=dropout_rate
        )
        self.ln1 = torch.nn.LayerNorm(lstm_dim * 2)
        self.enhance1 = SpatialGroupEnhance_for_1D(groups=20)
        self.out_attentions3 = LinkAttention(hidden_dim, n_heads)

        # protein
        self.protein_embed = nn.Embedding(27, embedding_dim, padding_idx=0)
        self.mut_seq_embed = nn.Embedding(2, embedding_dim, padding_idx=0)
        nn.init.zeros_(self.mut_seq_embed.weight[0])
        nn.init.normal_(self.mut_seq_embed.weight[1], std=0.02)
        self.protein_input_fc = nn.Linear(embedding_dim, lstm_dim)
        self.protein_lstm = nn.LSTM(
            lstm_dim, lstm_dim, 2, batch_first=True, bidirectional=True, dropout=dropout_rate
        )
        self.ln2 = torch.nn.LayerNorm(lstm_dim * 2)
        self.enhance2 = SpatialGroupEnhance_for_1D(groups=200)
        self.out_attentions2 = LinkAttention(hidden_dim, n_heads)
        self.kan_head = KANHead(hidden_dim * 2, grid_size=5, spline_order=3)
        self.one_hot_embed = nn.Embedding(21, 96)
        self.proj_aa = nn.Linear(96, 512)
        self.proj_esm = nn.Linear(1280, 512)

        self.mut_embed = nn.Embedding(2, 512)
        nn.init.zeros_(self.mut_embed.weight[0])
        nn.init.normal_(self.mut_embed.weight[1], std=0.03)

        self.proj_uni = nn.Linear(512, 512)
        self.gcn_d = GraphEncoder()
        self.gcn_p = GraphEncoder()
        self.can_layer_emb = CAN_Layer(hidden_dim=hidden_dim)

        # mutation-center local branch + residual correction
        self.use_local_branch = use_local_branch
        fusion_dim = hidden_dim * 4
        if use_local_branch:
            self.mut_local = MutLocalBranch(in_dim=512, hidden_dim=hidden_dim, out_dim=hidden_dim)
            self.mut_gating = MutCondGating(
                local_dim=hidden_dim, hidden_dim=hidden_dim, scale=residual_gate_scale
            )

        self.fusion_graph_seq = nn.Linear(fusion_dim, hidden_dim * 2)
        self.pwff_1 = nn.Linear(fusion_dim, fusion_dim)
        self.pwff_2 = nn.Linear(fusion_dim, fusion_dim)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        from checkpoint import migrate_state_dict

        return super().load_state_dict(migrate_state_dict(state_dict), strict=strict, assign=assign)

    def forward(self, data, stu_d, stu_p):
        batchsize = len(data.sm)
        smiles = data.smiles.view(batchsize, -1)
        protein = data.protein.view(batchsize, -1)
        smiles_lengths = data.smiles_lengths
        protein_lengths = data.protein_lengths

        # sequence branches
        smiles_emb = self.smiles_embed(smiles)
        smiles_emb = self.smiles_input_fc(smiles_emb)
        smiles_emb = self.enhance1(smiles_emb)

        protein_emb = self.protein_embed(protein)
        if self.seq_mut_inject and hasattr(data, "mut_flag_seq"):
            mut_flag_seq = data.mut_flag_seq.view(batchsize, -1)
            protein_emb = protein_emb + self.mut_seq_embed(mut_flag_seq)
        protein_emb = self.protein_input_fc(protein_emb)
        protein_emb = self.enhance2(protein_emb)

        smiles_emb, _ = self.smiles_lstm(smiles_emb)
        smiles_emb = self.ln1(smiles_emb)
        protein_emb, _ = self.protein_lstm(protein_emb)
        protein_emb = self.ln2(protein_emb)

        smiles_mask = self.generate_masks(smiles_emb, smiles_lengths)
        protein_mask = self.generate_masks(protein_emb, protein_lengths)
        prot, drug = self.can_layer_emb(protein_emb, smiles_emb, protein_mask, smiles_mask)
        smiles_out = self.out_attentions3(drug, smiles_mask.unsqueeze(1))
        protein_out = self.out_attentions2(prot, protein_mask.unsqueeze(1))

        # graph branches
        x_aa = self.proj_aa(self.one_hot_embed(stu_p.native_x.long()))
        x_esm = self.proj_esm(stu_p.x.float())
        if self.graph_mut_inject:
            x_mut = self.mut_embed(stu_p.mut_flag.long())
        else:
            x_mut = torch.zeros(x_aa.size(0), x_aa.size(-1), device=x_aa.device)
        x_prot = F.relu(x_aa + x_esm + x_mut)

        gcn_g_featp = self.gcn_p(x_prot, stu_p)

        # Apply mutation-conditioned gating only to mutant samples.
        if self.use_local_branch:
            if hasattr(stu_p, "local_mask"):
                local_emb = pool_centers_mean(
                    self.mut_local, x_prot, stu_p, batchsize, build_local_mask
                )
                # Determine which graphs in this batch actually have a mutant
                # k-hop neighbourhood (local_mask has at least one True node).
                graph_has_local = torch.zeros(batchsize, dtype=torch.bool, device=x_prot.device)
                if stu_p.local_mask.any():
                    mutant_graph_ids = stu_p.batch[stu_p.local_mask].unique()
                    graph_has_local[mutant_graph_ids] = True
            else:
                local_emb = x_prot.new_zeros(batchsize, self.mut_local.out_dim)
                graph_has_local = torch.zeros(batchsize, dtype=torch.bool, device=x_prot.device)

            delta_seq, delta_graph = self.mut_gating(local_emb)

            # mask: [B, 1] float, 1.0 for mutant, 0.0 for WT.
            mut_mask = graph_has_local.float().unsqueeze(-1)  # [B, 1]
            masked_delta_seq = delta_seq * mut_mask
            masked_delta_graph = delta_graph * mut_mask

            protein_out = protein_out * (1.0 + masked_delta_seq)
            gcn_g_featp = gcn_g_featp * (1.0 + masked_delta_graph)

        xd = self.proj_uni(stu_d.x.float())
        gcn_g_featd = self.gcn_d(xd, stu_d)

        # Fuse sequence and graph representations.
        joint_emb = torch.cat([protein_out, smiles_out], dim=1)
        joint_stu = torch.cat([gcn_g_featp, gcn_g_featd], dim=-1)
        out = torch.cat([joint_emb, joint_stu], dim=-1)

        pwff = self.pwff_1(out)
        pwff = self.relu(pwff)
        pwff = self.dropout(pwff)
        pwff = self.pwff_2(pwff)
        out = pwff + out

        fused = self.dropout(self.relu(self.fusion_graph_seq(out)))
        out = self.kan_head(fused)

        return out, fused

    @staticmethod
    def generate_masks(adj, lengths):
        lengths = torch.as_tensor(lengths, device=adj.device).reshape(-1, 1)
        return torch.arange(adj.shape[1], device=adj.device) < lengths
