"""
Core TopoNC model components and training losses.

Architecture: DualStreamEncoder + fixed simplex ETF prototypes.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCN2Conv
from torch_geometric.typing import Adj


def generate_simplex_etf(
    num_classes: int,
    feat_dim: int,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Generate a simplex ETF prototype matrix with unit-norm rows."""
    k = int(num_classes)
    d = int(feat_dim)

    if k < 2:
        raise ValueError(f"num_classes must be at least 2, got {k}.")
    if d < k - 1:
        raise ValueError(f"feat_dim must be >= num_classes - 1, got feat_dim={d}, num_classes={k}.")

    device = device if device is not None else torch.device("cpu")
    calc_dtype = torch.float64

    eye = torch.eye(k, device=device, dtype=calc_dtype)
    ones = torch.ones((k, k), device=device, dtype=calc_dtype)
    centered = eye - ones / k

    q, _ = torch.linalg.qr(centered, mode="reduced")
    basis = q[:, : (k - 1)]
    etf = ((k / (k - 1)) ** 0.5) * basis

    if d > k - 1:
        etf = F.pad(etf, (0, d - (k - 1)), value=0.0)

    etf = etf.to(dtype=dtype)
    return F.normalize(etf, p=2, dim=1)


class MLP(nn.Module):
    """Two-layer MLP used by the feature stream."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = float(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = F.relu(x, inplace=True)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        return x


class DualStreamEncoder(nn.Module):
    """Fuse a GCN2 topology stream with an MLP feature stream."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        dropout: float = 0.2,
        gcn2_alpha: float = 0.1,
        gcn2_theta: float = 0.5,
        gcn2_shared_weights: bool = True,
        gate_per_dim: bool = True,
        projector_hidden: Optional[int] = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)
        self.gate_per_dim = bool(gate_per_dim)

        self.mlp_stream = MLP(in_dim, hidden_dim, hidden_dim, dropout=dropout)

        self.gnn_in = nn.Linear(in_dim, hidden_dim)
        self.gcn2_1 = GCN2Conv(
            channels=hidden_dim,
            alpha=gcn2_alpha,
            theta=gcn2_theta,
            layer=1,
            shared_weights=gcn2_shared_weights,
            normalize=True,
        )
        self.gcn2_2 = GCN2Conv(
            channels=hidden_dim,
            alpha=gcn2_alpha,
            theta=gcn2_theta,
            layer=2,
            shared_weights=gcn2_shared_weights,
            normalize=True,
        )

        gate_out = hidden_dim if self.gate_per_dim else 1
        self.gate = nn.Linear(2 * hidden_dim, gate_out)

        proj_h = int(projector_hidden) if projector_hidden is not None else hidden_dim
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, proj_h),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(proj_h, out_dim),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: Optional[Tensor] = None,
        *,
        return_alpha: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        z_feat = self.mlp_stream(x)

        x0 = self.gnn_in(x)
        x0 = F.relu(x0, inplace=True)
        if self.dropout > 0:
            x0 = F.dropout(x0, p=self.dropout, training=self.training)

        h = self.gcn2_1(x0, x0, edge_index, edge_weight=edge_weight)
        h = F.relu(h, inplace=True)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        z_topo = self.gcn2_2(h, x0, edge_index, edge_weight=edge_weight)

        gate_in = torch.cat([z_topo, z_feat], dim=-1)
        alpha_raw = torch.sigmoid(self.gate(gate_in))

        alpha = alpha_raw
        if not self.gate_per_dim:
            alpha = alpha.expand(-1, self.hidden_dim)

        z_pre = alpha * z_feat + (1.0 - alpha) * z_topo
        z = self.projector(z_pre)
        z = F.normalize(z, p=2, dim=-1)

        if return_alpha:
            return z, alpha_raw
        return z


Views = Union[Tensor, Sequence[Tensor]]


class Model(nn.Module):
    """TopoNC wrapper around the encoder and fixed simplex prototypes."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        feat_dim: int,
        *,
        k_old: int,
        k_total: int,
        dropout: float = 0.2,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        **encoder_kwargs,
    ):
        super().__init__()
        self.k_old = int(k_old)
        self.k_total = int(k_total)
        self.feat_dim = int(feat_dim)

        if self.k_old <= 0 or self.k_total <= 0 or self.k_old > self.k_total:
            raise ValueError(f"Invalid class configuration: k_old={k_old}, k_total={k_total}.")
        if self.feat_dim < self.k_total - 1:
            raise ValueError(
                f"feat_dim must be large enough for the simplex ETF, got feat_dim={feat_dim}, k_total={k_total}."
            )

        self.encoder = DualStreamEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            dropout=dropout,
            gate_per_dim=False,
            **encoder_kwargs,
        )

        prototypes = generate_simplex_etf(
            num_classes=self.k_total,
            feat_dim=self.feat_dim,
            device=device if device is not None else torch.device("cpu"),
            dtype=dtype,
        )
        self.register_buffer("prototypes", prototypes, persistent=True)

    def encode(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: Optional[Tensor] = None,
        *,
        return_alpha: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Encode a single view."""
        return self.encoder(x, edge_index, edge_weight=edge_weight, return_alpha=return_alpha)

    def encode_views(
        self,
        views: Sequence[Tensor],
        edge_index: Adj,
        edge_weight: Optional[Tensor] = None,
        edge_index_views: Optional[Sequence[Adj]] = None,
        *,
        return_alpha: bool = False,
    ) -> Union[List[Tensor], Tuple[List[Tensor], List[Tensor]]]:
        """Encode multiple views with shared or per-view graph structure."""
        zs: List[Tensor] = []
        alphas: List[Tensor] = []

        if edge_index_views is None:
            for view in views:
                if return_alpha:
                    z, alpha = self.encode(view, edge_index, edge_weight=edge_weight, return_alpha=True)
                    zs.append(z)
                    alphas.append(alpha)
                else:
                    zs.append(self.encode(view, edge_index, edge_weight=edge_weight))
        else:
            if len(edge_index_views) != len(views):
                raise ValueError("edge_index_views must have the same length as views.")
            for view, edge_index_view in zip(views, edge_index_views):
                if return_alpha:
                    z, alpha = self.encode(view, edge_index_view, edge_weight=edge_weight, return_alpha=True)
                    zs.append(z)
                    alphas.append(alpha)
                else:
                    zs.append(self.encode(view, edge_index_view, edge_weight=edge_weight))

        return (zs, alphas) if return_alpha else zs

    def forward(
        self,
        x_or_views: Views,
        edge_index: Adj,
        edge_weight: Optional[Tensor] = None,
        edge_index_views: Optional[Sequence[Adj]] = None,
        *,
        return_alpha: bool = False,
    ):
        """
        Forward pass.

        Returns:
            Single input: ``(z, prototypes)`` or ``(z, prototypes, alpha)``
            Multi-view input: ``([z1, ...], prototypes)`` or ``([z1, ...], prototypes, [a1, ...])``
        """
        if isinstance(x_or_views, (list, tuple)):
            if return_alpha:
                z_list, alpha_list = self.encode_views(
                    x_or_views,
                    edge_index,
                    edge_weight=edge_weight,
                    edge_index_views=edge_index_views,
                    return_alpha=True,
                )
                return z_list, self.prototypes, alpha_list

            z_list = self.encode_views(
                x_or_views,
                edge_index,
                edge_weight=edge_weight,
                edge_index_views=edge_index_views,
            )
            return z_list, self.prototypes

        if return_alpha:
            z, alpha = self.encode(x_or_views, edge_index, edge_weight=edge_weight, return_alpha=True)
            return z, self.prototypes, alpha

        z = self.encode(x_or_views, edge_index, edge_weight=edge_weight)
        return z, self.prototypes


class SinkhornKnopp(nn.Module):
    """Generate balanced soft assignments for pseudo-labeling."""

    def __init__(self, epsilon: float = 0.05, num_iters: int = 3, make_balanced: bool = True):
        super().__init__()
        self.epsilon = float(epsilon)
        self.num_iters = int(num_iters)
        self.make_balanced = bool(make_balanced)

    @torch.no_grad()
    def forward(self, scores: Tensor) -> Tensor:
        if scores.dim() != 2:
            raise ValueError(f"scores must be 2D with shape (N, K), got {tuple(scores.shape)}.")

        n, k = scores.shape
        logits = scores / self.epsilon
        logits = logits - logits.max(dim=1, keepdim=True).values
        q = torch.exp(logits).t().contiguous()
        q = q / (q.sum() + 1e-12)

        if self.make_balanced:
            r = torch.full((k,), 1.0 / k, device=q.device, dtype=q.dtype)
            c = torch.full((n,), 1.0 / n, device=q.device, dtype=q.dtype)
            for _ in range(self.num_iters):
                q = q * (r / (q.sum(dim=1) + 1e-12)).unsqueeze(1)
                q = q * (c / (q.sum(dim=0) + 1e-12)).unsqueeze(0)

        q = (q / (q.sum(dim=0, keepdim=True) + 1e-12)).t().contiguous()
        return q.detach()


class ProtoCL_Loss(nn.Module):
    """Prototype contrastive loss implemented with cross-entropy."""

    def __init__(self, tau: float = 0.2, beta: float = 5.0, reduction: str = "mean"):
        super().__init__()
        self.tau = tau
        self.beta = beta
        self.reduction = reduction

    def forward(self, z: Tensor, pos_idx: Tensor, prototypes: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is not None:
            z = z[mask]
            pos_idx = pos_idx[mask]

        if z.numel() == 0:
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        z = F.normalize(z, p=2, dim=1)
        prototypes = F.normalize(prototypes, p=2, dim=1)

        sim = torch.mm(z, prototypes.t())
        logits = sim / self.tau + self.beta * sim
        pos_sim = sim.gather(1, pos_idx.view(-1, 1))
        logits.scatter_(1, pos_idx.view(-1, 1), pos_sim / self.tau)

        return F.cross_entropy(logits, pos_idx.long(), reduction=self.reduction)


def ntxent_loss(z1: Tensor, z2: Tensor, tau: float = 0.2) -> Tensor:
    """Standard NT-Xent loss for two normalized views."""
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.t()) / tau
    sim = sim - sim.max(dim=1, keepdim=True).values

    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, float("-inf"))

    positives = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ],
        dim=0,
    )
    return F.cross_entropy(sim, positives)


def supervised_ntxent_loss(z1: Tensor, z2: Tensor, labels: Tensor, tau: float = 0.2) -> Tensor:
    """Supervised contrastive loss over two augmented views."""
    device = z1.device
    features = torch.cat([z1, z2], dim=0)
    labels = torch.cat([labels, labels], dim=0)
    batch_size = features.shape[0]

    sim = torch.matmul(features, features.T) / tau
    sim = sim - torch.max(sim, dim=1, keepdim=True).values.detach()

    mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
    mask_eye = torch.eye(batch_size, device=device, dtype=torch.bool)
    mask_pos = mask_pos.masked_fill(mask_eye, False)

    exp_sim = torch.exp(sim).masked_fill(mask_eye, 0.0)
    denom = exp_sim.sum(dim=1, keepdim=True) + 1e-12
    log_probs = sim - torch.log(denom)

    has_positives = mask_pos.sum(dim=1) > 0
    if not has_positives.any():
        return torch.tensor(0.0, device=device, requires_grad=True)

    loss = -(mask_pos[has_positives] * log_probs[has_positives]).sum() / mask_pos[has_positives].sum()
    return loss


class IntervalDirichletEnergyLoss(nn.Module):
    """Keep Dirichlet energy within a target interval."""

    def __init__(self, min_val: float = 0.1, max_val: float = 0.6, reduction: str = "mean"):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.reduction = reduction

    def forward(self, z: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None) -> Tensor:
        row, col = edge_index[0], edge_index[1]
        diff = z[row] - z[col]
        sq_dist = (diff * diff).sum(dim=1)

        if edge_weight is not None:
            sq_dist = sq_dist * edge_weight

        current_energy = sq_dist.mean() if self.reduction == "mean" else sq_dist.sum()
        loss_lower = F.relu(self.min_val - current_energy)
        loss_upper = F.relu(current_energy - self.max_val)
        return loss_lower + loss_upper


class MinCut_Loss(nn.Module):
    """Differentiable MinCut loss with an orthogonality regularizer."""

    def __init__(self, lambda_ortho: float = 1.0):
        super().__init__()
        self.lambda_ortho = lambda_ortho

    def forward(self, s: Tensor, edge_index: Adj, edge_weight: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)

        adj = torch.sparse_coo_tensor(edge_index, edge_weight, (s.size(0), s.size(0)))

        as_mat = torch.sparse.mm(adj, s)
        s_t_as = torch.matmul(s.t(), as_mat)
        d_flat = torch.sparse.sum(adj, dim=1).to_dense()

        cut_numer = torch.trace(s_t_as)
        cut_denom = torch.sum(d_flat.unsqueeze(1) * (s**2))
        loss_cut = -cut_numer / (cut_denom + 1e-12)

        ss = torch.matmul(s.t(), s)
        identity = torch.eye(s.size(1), device=s.device, dtype=s.dtype)
        target = identity / (s.size(1) ** 0.5)
        loss_ortho = torch.norm(ss / (torch.norm(ss, p="fro") + 1e-12) - target, p="fro")

        loss = loss_cut + self.lambda_ortho * loss_ortho
        return loss, loss_cut, loss_ortho


def mse_classification_loss(features: Tensor, prototypes: Tensor, labels: Tensor, num_classes: int) -> Tensor:
    """Regression-style classification loss on prototype cosine scores."""
    logits = features @ prototypes.t()
    targets = F.one_hot(labels, num_classes=num_classes).float().to(features.device)
    return F.mse_loss(logits, targets, reduction="mean")
