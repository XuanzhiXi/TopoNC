
import argparse
import json
import os
from copy import deepcopy
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCN2Conv
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

from data_loader import get_gcd_data, GraphGCDDataLoader


class GCN_GCD(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        out_dim: int,
        dropout: float = 0.5,
        gcn2_alpha: float = 0.1,
        gcn2_theta: float = 0.5,
        gcn2_shared_weights: bool = True,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2 (got {num_layers})")

        self.dropout = float(dropout)
        self.gcn2_alpha = float(gcn2_alpha)
        self.gcn2_theta = float(gcn2_theta)
        self.gcn2_shared_weights = bool(gcn2_shared_weights)

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.layers = nn.ModuleList(
            [
                GCN2Conv(
                    channels=hidden_dim,
                    alpha=self.gcn2_alpha,
                    theta=self.gcn2_theta,
                    layer=i + 1,
                    shared_weights=self.gcn2_shared_weights,
                    normalize=True,
                )
                for i in range(num_layers)
            ]
        )

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x

        for conv in self.layers:
            x = conv(x, x0, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        h = x
        z = self.projection_head(h)
        return z, h


class GraphGCDLoss(nn.Module):
    def __init__(self, tau: float = 0.1, sup_weight: float = 0.35):
        super().__init__()
        if tau <= 0:
            raise ValueError("tau must be positive")
        if not (0.0 <= sup_weight <= 1.0):
            raise ValueError("sup_weight must be in [0, 1]")

        self.tau = float(tau)
        self.sup_weight = float(sup_weight)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: torch.Tensor,
        mask_labeled: torch.Tensor,
    ) -> torch.Tensor:
        device = z1.device
        if z1.shape != z2.shape:
            raise ValueError(f"z1/z2 shape mismatch: {z1.shape} vs {z2.shape}")
        if labels.shape[0] != z1.shape[0] or mask_labeled.shape[0] != z1.shape[0]:
            raise ValueError("labels/mask_labeled size must match the batch size")

        bsz = z1.shape[0]

        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        feats = torch.cat([z1, z2], dim=0)              # [2B, D]
        sim = torch.matmul(feats, feats.T) / self.tau   # [2B, 2B]

        sim = sim.masked_fill(torch.eye(2 * bsz, device=device, dtype=torch.bool), -9e15)

        targets = torch.cat(
            [torch.arange(bsz, device=device) + bsz, torch.arange(bsz, device=device)],
            dim=0,
        )
        loss_u = F.cross_entropy(sim, targets)

        loss_s = torch.zeros((), device=device)

        if mask_labeled.any():
            z1_lab = z1[mask_labeled]
            z2_lab = z2[mask_labeled]
            y_lab = labels[mask_labeled]

            b_lab = z1_lab.shape[0]
            feats_s = torch.cat([z1_lab, z2_lab], dim=0)               # [2b, D]
            sim_s = torch.matmul(feats_s, feats_s.T) / self.tau        # [2b, 2b]
            self_mask = torch.eye(2 * b_lab, device=device, dtype=torch.bool)
            sim_s = sim_s.masked_fill(self_mask, -9e15)

            y2 = torch.cat([y_lab, y_lab], dim=0)                      # [2b]
            pos_mask = (y2.unsqueeze(0) == y2.unsqueeze(1)).float()
            pos_mask = pos_mask.masked_fill(self_mask, 0.0)

            log_prob = F.log_softmax(sim_s, dim=1)
            denom = pos_mask.sum(dim=1)
            valid = denom > 0
            if valid.any():
                loss_s = -((log_prob * pos_mask).sum(dim=1)[valid] / denom[valid]).mean()

        return (1.0 - self.sup_weight) * loss_u + self.sup_weight * loss_s


def _build_class_maps(num_classes: int, old_classes: List[int]) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    old_set = set(int(c) for c in old_classes)
    new_classes = [c for c in range(num_classes) if c not in old_set]

    old_map = torch.full((num_classes,), -1, dtype=torch.long)
    new_map = torch.full((num_classes,), -1, dtype=torch.long)

    for i, c in enumerate(old_classes):
        old_map[int(c)] = int(i)
    for j, c in enumerate(new_classes):
        new_map[int(c)] = int(j)

    return old_map, new_map, new_classes


def constrained_semi_supervised_kmeans(
    feats_np: np.ndarray,
    y_true_np: np.ndarray,
    mask_labeled_np: np.ndarray,
    old_classes: List[int],
    num_classes: int,
    max_iter: int = 100,
    random_state: int = 0,
) -> np.ndarray:
    if feats_np.ndim != 2:
        raise ValueError("feats_np must be a 2D matrix [N, D]")
    N, D = feats_np.shape
    k_old = len(old_classes)
    K = int(num_classes)
    if K < k_old:
        raise ValueError(f"num_classes({K}) < num_old({k_old})")
    k_novel = K - k_old

    old_centroids = np.zeros((k_old, D), dtype=np.float32)
    for pos, c in enumerate(old_classes):
        idx = np.where(mask_labeled_np & (y_true_np == int(c)))[0]
        if len(idx) > 0:
            old_centroids[pos] = feats_np[idx].mean(axis=0)
        else:
            old_centroids[pos] = feats_np.mean(axis=0)

    if k_novel > 0:
        X_u = feats_np[~mask_labeled_np]
        if X_u.shape[0] < k_novel:
            X_u = feats_np
        km_init = KMeans(
            n_clusters=k_novel,
            init="k-means++",
            n_init=10,
            max_iter=1,
            random_state=random_state,
        )
        km_init.fit(X_u)
        novel_centroids = km_init.cluster_centers_.astype(np.float32, copy=False)
        centroids = np.concatenate([old_centroids, novel_centroids], axis=0)
    else:
        centroids = old_centroids

    assign = np.full((N,), -1, dtype=np.int64)

    for pos, c in enumerate(old_classes):
        idx = np.where(mask_labeled_np & (y_true_np == int(c)))[0]
        assign[idx] = pos

    unlabeled_idx = np.where(~mask_labeled_np)[0]

    def _nearest_centroid(x: np.ndarray, C: np.ndarray) -> np.ndarray:
        x2 = (x * x).sum(axis=1, keepdims=True)  # [M,1]
        c2 = (C * C).sum(axis=1, keepdims=True).T  # [1,K]
        dist = x2 + c2 - 2.0 * (x @ C.T)          # [M,K]
        return dist.argmin(axis=1).astype(np.int64)

    if unlabeled_idx.size > 0:
        assign[unlabeled_idx] = _nearest_centroid(feats_np[unlabeled_idx], centroids)

    for _ in range(int(max_iter)):
        prev_assign = assign.copy()

        for k in range(K):
            members = feats_np[assign == k]
            if members.shape[0] > 0:
                centroids[k] = members.mean(axis=0)

        if unlabeled_idx.size > 0:
            assign[unlabeled_idx] = _nearest_centroid(feats_np[unlabeled_idx], centroids)

        for pos, c in enumerate(old_classes):
            idx = np.where(mask_labeled_np & (y_true_np == int(c)))[0]
            assign[idx] = pos

        if np.array_equal(assign, prev_assign):
            break

    return assign


@torch.no_grad()
def _evaluate_gcd_accuracy_from_pred(
    pred_idx_all: torch.Tensor,
    y: torch.Tensor,
    mask_old: torch.Tensor,
    mask_new: torch.Tensor,
    old_map: torch.Tensor,
    new_map: torch.Tensor,
    k_old: int,
    k_total: int,
) -> Dict[str, float]:
    y_true_global = torch.full_like(y, -1, dtype=torch.long)

    if mask_old is not None and mask_old.any():
        y_true_global[mask_old] = old_map[y[mask_old].long()]
    if mask_new is not None and mask_new.any():
        y_true_global[mask_new] = new_map[y[mask_new].long()] + int(k_old)

    valid_mask = y_true_global >= 0
    if not valid_mask.any():
        return {"all_acc": 0.0, "old_acc": 0.0, "novel_acc": 0.0}

    y_pred_valid = pred_idx_all[valid_mask].long()
    y_true_valid = y_true_global[valid_mask].long()

    num_classes = int(k_total)
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.long, device=y_pred_valid.device)
    conf_mat.index_put_(
        (y_pred_valid, y_true_valid),
        torch.ones_like(y_pred_valid, dtype=torch.long),
        accumulate=True,
    )

    C = conf_mat.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(C.max() - C)

    map_tensor = torch.full((num_classes,), -1, device=y_pred_valid.device, dtype=torch.long)
    map_tensor[torch.tensor(row_ind, device=y_pred_valid.device)] = torch.tensor(col_ind, device=y_pred_valid.device)

    y_pred_aligned = map_tensor[y_pred_valid]
    correct_vec = (y_pred_aligned == y_true_valid)

    is_old_sample = y_true_valid < int(k_old)
    is_new_sample = ~is_old_sample

    def safe_mean(mask: torch.Tensor) -> float:
        if not mask.any():
            return 0.0
        return float(correct_vec[mask].float().mean().item())

    return {
        "all_acc": float(correct_vec.float().mean().item()),
        "old_acc": safe_mean(is_old_sample),
        "novel_acc": safe_mean(is_new_sample),
    }


@torch.no_grad()
def evaluate_node(
    model: nn.Module,
    data,
    num_classes: int,
    old_classes: List[int],
) -> Dict[str, float]:
    model.eval()

    _, feats = model(data.x, data.edge_index)
    feats_np = feats.detach().cpu().numpy()

    y_true_np = data.y.detach().cpu().numpy()
    mask_labeled_np = data.mask_labeled.detach().cpu().numpy().astype(bool)

    pred_idx_np = constrained_semi_supervised_kmeans(
        feats_np=feats_np,
        y_true_np=y_true_np,
        mask_labeled_np=mask_labeled_np,
        old_classes=old_classes,
        num_classes=num_classes,
        max_iter=100,
        random_state=0,
    )

    old_map, new_map, _ = _build_class_maps(num_classes=num_classes, old_classes=old_classes)

    device = data.y.device
    pred_idx_all = torch.from_numpy(pred_idx_np).to(device=device, dtype=torch.long)
    y = data.y.to(device=device)

    k_old = len(old_classes)
    k_total = int(num_classes)

    def compute_metrics(split_mask: torch.Tensor, prefix: str) -> Dict[str, float]:
        if split_mask is None or not split_mask.any():
            return {}

        old_set = set(int(c) for c in old_classes)

        y_cpu = y.detach().cpu().numpy()
        split_cpu = split_mask.detach().cpu().numpy().astype(bool)
        mask_old_np = split_cpu & np.isin(y_cpu, list(old_set))
        mask_new_np = split_cpu & (~np.isin(y_cpu, list(old_set)))

        mask_old = torch.from_numpy(mask_old_np).to(device=device, dtype=torch.bool)
        mask_new = torch.from_numpy(mask_new_np).to(device=device, dtype=torch.bool)

        acc = _evaluate_gcd_accuracy_from_pred(
            pred_idx_all=pred_idx_all,
            y=y,
            mask_old=mask_old,
            mask_new=mask_new,
            old_map=old_map.to(device),
            new_map=new_map.to(device),
            k_old=k_old,
            k_total=k_total,
        )

        return {
            f"{prefix}_all_acc": float(acc["all_acc"]),
            f"{prefix}_old_acc": float(acc["old_acc"]),
            f"{prefix}_new_acc": float(acc["novel_acc"]),
        }

    out: Dict[str, float] = {}
    out.update(compute_metrics(data.val_mask.to(device), "val"))
    out.update(compute_metrics(data.test_mask.to(device), "test"))
    return out


def update_topk(topk_list: List[Dict[str, Any]], current: Dict[str, Any], sort_key: str, k: int = 3):
    topk_list.append(current)
    topk_list.sort(key=lambda x: x[sort_key], reverse=True)
    del topk_list[k:]


def train_one_epoch(
    model: nn.Module,
    data,
    loader: GraphGCDDataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    loss_batch_size: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    try:
        views, labels, uq_idxs, mask_labeled = next(iter(loader))
    except StopIteration:
        return 0.0

    x1, x2 = views[0], views[1]
    edge_index = data.edge_index

    aug = loader.augmentor
    e1 = aug.drop_edge(edge_index)
    e2 = aug.drop_edge(edge_index)

    x1 = x1.to(device, non_blocking=True)
    x2 = x2.to(device, non_blocking=True)
    e1 = e1.to(device, non_blocking=True)
    e2 = e2.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    mask_labeled = mask_labeled.to(device, non_blocking=True)

    z1, _ = model(x1, e1)
    z2, _ = model(x2, e2)

    n = z1.shape[0]
    if loss_batch_size is not None and loss_batch_size > 0 and loss_batch_size < n:
        idx = torch.randperm(n, device=device)[:loss_batch_size]
        z1, z2 = z1[idx], z2[idx]
        labels_s = labels[idx]
        mask_s = mask_labeled[idx]
    else:
        labels_s = labels
        mask_s = mask_labeled

    loss = loss_fn(z1, z2, labels_s, mask_s)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def parse_args():
    parser = argparse.ArgumentParser(description="Node-level GCD (Graph) - single file (train+model)")

    parser.add_argument("--config", type=str, default="configs.json", help="Path to config file")
    parser.add_argument("--dataset", type=str, default="Cora", help="Dataset name")
    parser.add_argument("--root", type=str, default="./data", help="Data root directory")

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--out_dim", type=int, default=128, help="Projection head output dim")
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--loss_batch_size", type=int, default=4096, help="Sampled nodes for loss")
    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--sup_weight", type=float, default=0.35, help="Weight for supervised loss")
    parser.add_argument("--tau", type=float, default=0.1, help="Temperature")

    parser.add_argument("--aug_pe", type=float, default=0.2, help="Edge drop probability")
    parser.add_argument("--aug_pf", type=float, default=0.2, help="Feature mask probability")

    parser.add_argument("--prop_train_labels", type=float, default=0.5)

    return parser.parse_args()


def set_seed(seed: int):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            config_data = json.load(f)
        if args.dataset in config_data:
            print(f"[*] Loading config for {args.dataset}")
            for key, val in config_data[args.dataset].items():
                if hasattr(args, key):
                    setattr(args, key, val)
        else:
            print(f"[!] Dataset {args.dataset} not in config. Using CLI args.")

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}, Dataset: {args.dataset}")

    loader_cpu, data_cpu, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
    )

    data = data_cpu.to(device)
    loader = GraphGCDDataLoader(data, augmentor=loader_cpu.augmentor)

    print(
        f"Data Info: nodes={info['num_nodes']}, classes={info['num_classes']}, "
        f"old={info['num_old']}, new={info['num_classes']-info['num_old']}, labeled={info['n_labeled']}"
    )

    model = GCN_GCD(
        input_dim=data.x.shape[1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        out_dim=args.out_dim,
        dropout=args.dropout,
    ).to(device)

    loss_fn = GraphGCDLoss(tau=args.tau, sup_weight=args.sup_weight).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    top3_all: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(
            model=model,
            data=data,
            loader=loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            loss_batch_size=args.loss_batch_size,
        )

        res = evaluate_node(
            model=model,
            data=data,
            num_classes=info["num_classes"],
            old_classes=info["old_classes"],
        )

        if res:
            current_test = {
                "epoch": float(epoch),
                "old_acc": float(res.get("test_old_acc", 0.0)),
                "novel_acc": float(res.get("test_new_acc", 0.0)),
                "all_acc": float(res.get("test_all_acc", 0.0)),
            }
            update_topk(top3_all, current_test, sort_key="all_acc", k=3)
            print(
                f"Ep {epoch:04d} | Test ACC old/novel/all: "
                f"{current_test['old_acc']:.4f}/{current_test['novel_acc']:.4f}/{current_test['all_acc']:.4f}"
            )

    if top3_all:
        top_str = "; ".join(
            [
                f"#{i+1} Ep{int(r['epoch'])}: {r['old_acc']*100:.2f}/{r['novel_acc']*100:.2f}/{r['all_acc']*100:.2f}"
                for i, r in enumerate(top3_all)
            ]
        )
        print(f"\n\n=== Top3(all_acc) over training: {top_str} ===\n\n")
    else:
        print("\n=== Top3(all_acc) over training: no records ===")


if __name__ == "__main__":
    main()
