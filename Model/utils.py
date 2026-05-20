"""Utility helpers for training and evaluation."""

import os
import sys
import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor
from scipy.optimize import linear_sum_assignment
from torch_geometric.data import Data

from model import Model, SinkhornKnopp


@dataclass
class TrainConfig:
    epochs: int = 200
    warmup_epochs: int = 50

    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0

    tau_cls: float = 0.2
    tau_inst: float = 0.2
    tau_proto: float = 0.2
    beta_hard: float = 5.0

    cls_loss_type: str = "mse"

    inst_sup_weight: float = 1.0
    inst_self_weight: float = 1.0
    lambda_inst: float = 1.0
    lambda_cls: float = 1.0
    lambda_proto: float = 1.0
    lambda_dir: float = 0.1
    lambda_mincut: float = 0.1
    ortho_weight: float = 1.0

    sinkhorn_epsilon: float = 0.05
    sinkhorn_iters: int = 3
    sinkhorn_batch_size: int = 0
    sinkhorn_topk_ratio: float = 0.5

    confidence_init_ratio: float = 0.5
    confidence_max_ratio: float = 0.8
    confidence_rampup_epochs: int = 50

    dir_min: float = 0.01
    dir_max: float = 0.1

    contrastive_batch_size: int = 4096
    ckpt_dir: str = "checkpoints"
    ckpt_every: int = 25
    seed: int = 42


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class TeeIO:
    """Write to stdout/stderr and a log file at the same time."""

    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, s: str) -> int:
        n = 0
        for st in self.streams:
            try:
                n = st.write(s)
                st.flush()
            except Exception:
                pass
        return n

    def flush(self) -> None:
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def enable_console_and_file_logging(log_path: str) -> str:
    """Mirror stdout/stderr to a log file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_f = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = TeeIO(sys.__stdout__, log_f)
    sys.stderr = TeeIO(sys.__stderr__, log_f)
    print(f"[Logging] stdout/stderr redirected to: {log_path}")
    return log_path


def sample_indices(mask: Tensor, batch_size: int) -> Tensor:
    """Sample indices from a boolean mask."""
    idx = mask.nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return idx
    if batch_size <= 0 or idx.numel() <= batch_size:
        return idx
    perm = torch.randperm(idx.numel(), device=idx.device)[:batch_size]
    return idx[perm]


def build_old_class_map(num_classes: int, old_classes: list[int], device: torch.device) -> Tensor:
    """Map raw class ids to contiguous old-class indices."""
    m = torch.full((num_classes,), -1, device=device, dtype=torch.long)
    old = torch.tensor(old_classes, device=device, dtype=torch.long)
    m[old] = torch.arange(old.numel(), device=device, dtype=torch.long)
    return m


def build_new_class_map(num_classes: int, new_classes: list[int], device: torch.device) -> Tensor:
    """Map raw class ids to contiguous novel-class indices."""
    m = torch.full((num_classes,), -1, device=device, dtype=torch.long)
    new = torch.tensor(new_classes, device=device, dtype=torch.long)
    m[new] = torch.arange(new.numel(), device=device, dtype=torch.long)
    return m


@torch.no_grad()
def evaluate_gcd_accuracy(
    model: torch.nn.Module,
    data: Data,
    mask_old: Tensor,
    mask_new: Tensor,
    old_classes: list[int],
    new_classes: list[int],
    old_map: Tensor,
    new_map: Tensor,
    tau_cls: float = 1.0,
) -> Dict[str, float]:
    model.eval()

    z, m = model(data.x, data.edge_index, getattr(data, "edge_weight", None))
    sim = z @ m.t()
    y_pred = sim.argmax(dim=1)

    k_old = model.k_old
    y_true_global = torch.full_like(data.y, -1, dtype=torch.long)

    if mask_old is not None and mask_old.any():
        y_true_global[mask_old] = old_map[data.y[mask_old].long()]

    if mask_new is not None and mask_new.any():
        y_true_global[mask_new] = new_map[data.y[mask_new].long()] + k_old

    valid_mask = y_true_global >= 0
    if not valid_mask.any():
        return {"all_acc": 0.0, "old_acc": 0.0, "novel_acc": 0.0}

    y_pred_valid = y_pred[valid_mask]
    y_true_valid = y_true_global[valid_mask]

    num_classes = model.k_total
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.long, device=y_pred.device)
    conf_mat.index_put_(
        (y_pred_valid, y_true_valid),
        torch.ones_like(y_pred_valid, dtype=torch.long),
        accumulate=True,
    )

    cost = conf_mat.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost.max() - cost)

    map_tensor = torch.full((num_classes,), -1, device=y_pred.device, dtype=torch.long)
    map_tensor[torch.tensor(row_ind, device=y_pred.device)] = torch.tensor(col_ind, device=y_pred.device)

    y_pred_aligned = map_tensor[y_pred_valid]
    correct_vec = y_pred_aligned == y_true_valid

    is_old_sample = y_true_valid < k_old
    is_new_sample = ~is_old_sample

    def safe_mean(vec_mask: Tensor) -> float:
        if not vec_mask.any():
            return 0.0
        return float(correct_vec[vec_mask].float().mean().item())

    return {
        "all_acc": float(correct_vec.float().mean().item()),
        "old_acc": safe_mean(is_old_sample),
        "novel_acc": safe_mean(is_new_sample),
    }


def apply_old_class_masking(
    scores: Tensor,
    k_old: int,
    k_total: int,
    ratio: float,
    ref_count: Optional[int] = None,
) -> Tensor:
    """Keep only the top-scoring fraction for old-class slots."""
    del ref_count

    if ratio <= 0.0 or ratio >= 1.0 or k_old <= 0:
        return scores

    n_unlab = scores.size(0)
    expected_chunk = n_unlab / k_total
    k_limit = int(expected_chunk * ratio)
    if k_limit <= 0:
        return scores

    old_scores = scores[:, :k_old]
    topk_vals, _ = torch.topk(old_scores, k=k_limit, dim=0, largest=True)
    cutoffs = topk_vals[-1, :]

    mask = old_scores < cutoffs.unsqueeze(0)
    scores_mod = scores.clone()
    scores_mod[:, :k_old] = old_scores.masked_fill(mask, float("-inf"))
    return scores_mod


def compute_confidence_mask(
    pos_idx: Tensor,
    edge_index: Tensor,
    mask_unlab: Tensor,
    current_epoch: int,
    cfg: TrainConfig,
) -> Tensor:
    """Build a class-balanced confidence mask from neighborhood agreement."""
    n = pos_idx.size(0)
    device = pos_idx.device

    valid_mask = pos_idx >= 0
    row, col = edge_index
    edge_valid = valid_mask[row] & valid_mask[col]
    match = ((pos_idx[row] == pos_idx[col]) & edge_valid).float()

    correct_neighbors = torch.zeros(n, device=device)
    correct_neighbors.scatter_add_(0, col, match)

    total_degree = torch.zeros(n, device=device)
    total_degree.scatter_add_(0, col, torch.ones_like(match))

    consistency = correct_neighbors / (total_degree + 1e-6)

    phase2_steps = max(0, current_epoch - cfg.warmup_epochs)
    progress = min(1.0, phase2_steps / float(cfg.confidence_rampup_epochs))
    ratio = cfg.confidence_init_ratio + (cfg.confidence_max_ratio - cfg.confidence_init_ratio) * progress

    unlab_idx = mask_unlab.nonzero(as_tuple=False).view(-1)
    if unlab_idx.numel() == 0:
        return torch.zeros(n, dtype=torch.bool, device=device)

    unlab_pseudo_y = pos_idx[unlab_idx]
    unlab_scores = consistency[unlab_idx]

    final_mask = torch.zeros(n, dtype=torch.bool, device=device)
    unique_classes = torch.unique(unlab_pseudo_y)

    for c in unique_classes.tolist():
        if c < 0:
            continue

        c_mask_local = unlab_pseudo_y == c
        if not c_mask_local.any():
            continue

        c_scores = unlab_scores[c_mask_local]
        n_c = c_scores.numel()
        k_c = max(1, int(n_c * ratio))

        if k_c >= n_c:
            cutoff = 0.0
        else:
            cutoff = torch.topk(c_scores, k=k_c, largest=True).values[-1]

        c_indices_global = unlab_idx[c_mask_local]
        accepted_mask = c_scores >= cutoff
        final_mask[c_indices_global[accepted_mask]] = True

    return final_mask


def batched_matrix_dot(z: Tensor, m: Tensor, batch_size: int = 10000) -> Tensor:
    """Compute z @ m.T in chunks to reduce peak memory usage."""
    n = z.size(0)
    if n <= batch_size:
        return torch.mm(z, m.t())

    logits_list = []
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        logits_chunk = torch.mm(z[i:end], m.t())
        logits_list.append(logits_chunk)
    return torch.cat(logits_list, dim=0)


@torch.no_grad()
def compute_sinkhorn_pos_idx(
    model: Model,
    sinkhorn: SinkhornKnopp,
    data: Data,
    mask_lab: Tensor,
    mask_unlab: Tensor,
    old_map: Tensor,
    cfg: TrainConfig,
) -> Tensor:
    """Build prototype targets for labeled and unlabeled nodes."""
    model.eval()
    z, m = model(data.x, data.edge_index, getattr(data, "edge_weight", None))
    sim = batched_matrix_dot(z, m, batch_size=20000)

    n = sim.size(0)
    pos_idx = torch.full((n,), -1, device=sim.device, dtype=torch.long)

    y_old_all = old_map[data.y.long()]
    pos_idx[mask_lab] = y_old_all[mask_lab]

    unlab_idx = mask_unlab.nonzero(as_tuple=False).view(-1)
    if unlab_idx.numel() == 0:
        return pos_idx

    if cfg.sinkhorn_batch_size and unlab_idx.numel() > cfg.sinkhorn_batch_size:
        perm = torch.randperm(unlab_idx.numel(), device=sim.device)[: cfg.sinkhorn_batch_size]
        unlab_idx = unlab_idx[perm]

    scores = sim[unlab_idx]

    if cfg.sinkhorn_topk_ratio > 0 and model.k_old > 0:
        scores = apply_old_class_masking(
            scores,
            model.k_old,
            model.k_total,
            cfg.sinkhorn_topk_ratio,
            ref_count=int(mask_lab.sum().item()),
        )

    q = sinkhorn(scores)
    pos_idx[unlab_idx] = q.argmax(dim=1)
    return pos_idx
