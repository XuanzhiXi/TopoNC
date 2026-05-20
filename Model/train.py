"""
train.py

"""

from __future__ import annotations

import argparse
import os
import json
from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data_loader import GraphGCDDataLoader, get_gcd_data
from model import (
    IntervalDirichletEnergyLoss,
    ProtoCL_Loss,
    Model,
    SinkhornKnopp,
    ntxent_loss,
    supervised_ntxent_loss,
    MinCut_Loss,
    mse_classification_loss,
)
from utils import (
    TrainConfig,
    set_seed,
    enable_console_and_file_logging,
    sample_indices,
    build_old_class_map,
    build_new_class_map,
    evaluate_gcd_accuracy,
    compute_sinkhorn_pos_idx,
    compute_confidence_mask,
)


def train_one_step(
    model: Model,
    optimizer: torch.optim.Optimizer,
    data: Data,
    views: list[Tensor],
    mask_lab: Tensor,
    uq_idxs: Tensor,
    pos_idx_epoch: Tensor,
    mask_confident: Tensor,
    old_map: Tensor,
    cfg: TrainConfig,
    augmentor_drop_edge,
) -> None:
    """Run one optimization step."""
    model.train()

    ei1 = augmentor_drop_edge(data.edge_index)
    ei2 = augmentor_drop_edge(data.edge_index)

    z_list, m = model(views, data.edge_index, edge_index_views=[ei1, ei2])
    z1, z2 = z_list[0], z_list[1]

    if uq_idxs is not None:
        target_pos_idx = pos_idx_epoch[uq_idxs]
        batch_mask_conf = mask_confident[uq_idxs]
        if mask_lab.size(0) > uq_idxs.size(0):
            batch_mask_lab = mask_lab[uq_idxs]
        else:
            batch_mask_lab = mask_lab
    else:
        target_pos_idx = pos_idx_epoch
        batch_mask_conf = mask_confident
        batch_mask_lab = mask_lab

    mask_train_effective = (batch_mask_lab | batch_mask_conf) & (target_pos_idx >= 0)
    loss_supcon = torch.tensor(0.0, device=z1.device)
    loss_selfsup = torch.tensor(0.0, device=z1.device)
    idx_sup = sample_indices(mask_lab, cfg.contrastive_batch_size)

    if idx_sup.numel() > 1:
        y_batch_old = old_map[data.y[idx_sup].long()]
        valid_mask_sup = (y_batch_old >= 0)
        if valid_mask_sup.any():
            loss_supcon = supervised_ntxent_loss(
                z1[idx_sup][valid_mask_sup],
                z2[idx_sup][valid_mask_sup],
                y_batch_old[valid_mask_sup],
                tau=cfg.tau_inst,
            )

    num_nodes = z1.size(0)
    if num_nodes <= cfg.contrastive_batch_size:
        idx_self = torch.arange(num_nodes, device=z1.device)
    else:
        idx_self = torch.randperm(num_nodes, device=z1.device)[:cfg.contrastive_batch_size]
    
    if idx_self.numel() > 1:
        loss_selfsup = ntxent_loss(
            z1[idx_self], z2[idx_self], tau=cfg.tau_inst
        )
            
    loss_inst = loss_supcon * cfg.inst_sup_weight + loss_selfsup * (1 - cfg.inst_sup_weight)
    loss_proto = torch.tensor(0.0, device=z1.device)
    if mask_train_effective.any():
        proto_loss_fn = ProtoCL_Loss(tau=cfg.tau_proto, beta=cfg.beta_hard, reduction="mean").to(z1.device)
        loss_proto = proto_loss_fn(z=z1, pos_idx=target_pos_idx, prototypes=m, mask=mask_train_effective)

    loss_cls = torch.tensor(0.0, device=z1.device)
    
    if mask_train_effective.any():
        z_eff = z1[mask_train_effective]
        targets_eff = target_pos_idx[mask_train_effective]

        if cfg.cls_loss_type == "mse":
            loss_cls = mse_classification_loss(
                features=z_eff,
                prototypes=m,
                labels=targets_eff,
                num_classes=model.k_total,
            )
        elif cfg.cls_loss_type == "ce":
            logits = (z_eff @ m.t()) / cfg.tau_cls
            loss_cls = F.cross_entropy(logits, targets_eff)
        else:
            raise ValueError(f"Unknown cls_loss_type: {cfg.cls_loss_type}")

    logits_all = (z1 @ m.t()) / cfg.tau_cls
    s_dist = F.softmax(logits_all, dim=1)

    mincut_fn = MinCut_Loss(lambda_ortho=cfg.ortho_weight).to(z1.device)
    loss_mc, _, _ = mincut_fn(s_dist, data.edge_index)

    dir_loss_fn = IntervalDirichletEnergyLoss(
        min_val=cfg.dir_min, max_val=cfg.dir_max, reduction="mean"
    ).to(z1.device)
    loss_dir = dir_loss_fn(z1, data.edge_index, getattr(data, "edge_weight", None))

    loss = (
        cfg.lambda_inst * loss_inst +
        cfg.lambda_proto * loss_proto +
        cfg.lambda_cls * loss_cls +
        cfg.lambda_mincut * loss_mc +
        cfg.lambda_dir * loss_dir
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if cfg.grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
    optimizer.step()


def update_topk(topk: List[dict[str, float]], record: dict[str, float], key: str, k: int = 3) -> None:
    """Maintain top-k records sorted by a target key."""
    topk.append(record)
    topk.sort(key=lambda x: x[key], reverse=True)
    if len(topk) > k:
        del topk[k:]

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TopoNC training")

    p.add_argument("--dataset", type=str, default="Cora", choices=["Cora", "Computers", "Photo", "Wiki", "CS", "Physics"])
    p.add_argument("--root", type=str, default="./dataset")
    p.add_argument("--prop_train_labels", type=float, default=0.5)
    p.add_argument("--aug_pe", type=float, default=0.2)
    p.add_argument("--aug_pf", type=float, default=0.2)
    p.add_argument("--class_split_seed", type=int, default=0)
    p.add_argument("--sampling_seed", type=int, default=0)

    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--feat_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--k_total", type=int, default=0, help="Use the dataset class count when set to 0.")

    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--warmup_epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--tau_cls", type=float, default=0.2)
    p.add_argument("--tau_inst", type=float, default=0.2)
    p.add_argument("--tau_proto", type=float, default=0.2)
    p.add_argument("--beta_hard", type=float, default=1.0)
    p.add_argument("--cls_loss_type", type=str, default="mse", choices=["mse", "ce"], help="Classification loss type.")
    p.add_argument("--inst_sup_weight", type=float, default=0.15)
    p.add_argument("--lambda_inst", type=float, default=1.0)
    p.add_argument("--lambda_proto", type=float, default=1.0)
    p.add_argument("--lambda_cls", type=float, default=1.0)
    p.add_argument("--lambda_dir", type=float, default=0.1)
    p.add_argument("--ortho_weight", type=float, default=1.0, help="Weight of the MinCut balance term.")
    p.add_argument("--lambda_mincut", type=float, default=0.1, help="Weight of the MinCut loss.")

    p.add_argument("--dir_min", type=float, default=0.01)
    p.add_argument("--dir_max", type=float, default=0.1)

    p.add_argument("--sinkhorn_epsilon", type=float, default=0.05)
    p.add_argument("--sinkhorn_iters", type=int, default=3)
    p.add_argument("--sinkhorn_batch_size", type=int, default=0)
    p.add_argument("--sinkhorn_topk_ratio", type=float, default=0.8, help="Top-k admission ratio for known classes.")
    p.add_argument("--confidence_init_ratio", type=float, default=0.1, help="Initial confidence retention ratio.")
    p.add_argument("--confidence_max_ratio", type=float, default=0.95, help="Maximum confidence retention ratio.")
    p.add_argument("--confidence_rampup_epochs", type=int, default=100, help="Epochs used to ramp up confidence filtering.")

    p.add_argument("--contrastive_batch_size", type=int, default=4096)
    p.add_argument("--config", type=str, default="configs.json", help="Path to the parameters config file")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_data = json.load(f)
        if args.dataset in config_data:
            print(f"[*] Loading specific configs for dataset: {args.dataset}")
            dataset_params = config_data[args.dataset]
            for key, value in dataset_params.items():
                if hasattr(args, key):
                    setattr(args, key, value)
                else:
                    print(f"    - [Warning] key '{key}' not found in argparse, skipping.")
        else:
            print(f"[!] No specific config found for {args.dataset} in {args.config}, using defaults.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    
    cfg = TrainConfig(
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        tau_cls=args.tau_cls,
        tau_inst=args.tau_inst,
        tau_proto=args.tau_proto,
        beta_hard=args.beta_hard,
        cls_loss_type=args.cls_loss_type,
        inst_sup_weight=args.inst_sup_weight,
        lambda_inst=args.lambda_inst,
        lambda_cls=args.lambda_cls,
        lambda_proto=args.lambda_proto,
        lambda_dir=args.lambda_dir,
        dir_min=args.dir_min,
        dir_max=args.dir_max,
        lambda_mincut=args.lambda_mincut,
        ortho_weight=args.ortho_weight,
        sinkhorn_epsilon=args.sinkhorn_epsilon,
        sinkhorn_iters=args.sinkhorn_iters,
        contrastive_batch_size=args.contrastive_batch_size,
        sinkhorn_batch_size=args.sinkhorn_batch_size,
        sinkhorn_topk_ratio=args.sinkhorn_topk_ratio,
        confidence_init_ratio=args.confidence_init_ratio,
        confidence_max_ratio=args.confidence_max_ratio,
        confidence_rampup_epochs=args.confidence_rampup_epochs,
        seed=args.seed,
    )

    log_path = os.path.join(os.path.dirname(__file__), "train.log")
    enable_console_and_file_logging(log_path)

    train_loader_cpu, data_cpu, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
        class_split_seed=args.class_split_seed,
        sampling_seed=args.sampling_seed,
    )

    data = data_cpu.to(device)
    augmentor = train_loader_cpu.augmentor
    train_loader = GraphGCDDataLoader(data, augmentor=augmentor)

    num_classes = int(info["num_classes"])
    old_classes = info["old_classes"]
    new_classes = info["new_classes"]
    k_old = int(info["num_old"])
    k_total = int(args.k_total) if args.k_total and args.k_total > 0 else num_classes

    old_map = build_old_class_map(num_classes, old_classes, device)
    new_map = build_new_class_map(num_classes, new_classes, device)

    model = Model(
        in_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        feat_dim=args.feat_dim,
        k_old=k_old,
        k_total=k_total,
        dropout=args.dropout,
        device=device,
    ).to(device)

    sinkhorn = SinkhornKnopp(
        epsilon=args.sinkhorn_epsilon, num_iters=args.sinkhorn_iters, make_balanced=True
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    mask_unlab_all = getattr(data, "mask_unlabeled_all", ~data.mask_labeled)

    top3_all: List[dict[str, float]] = []

    print(f"=== Start Single-Phase Training ({args.cls_loss_type.upper()}) ===")

    for epoch in range(1, cfg.epochs + 1):
        pos_idx_epoch = compute_sinkhorn_pos_idx(
            model, sinkhorn, data, data.mask_labeled, mask_unlab_all, old_map, cfg
        )

        mask_confident = compute_confidence_mask(
            pos_idx_epoch, data.edge_index, mask_unlab_all, epoch, cfg
        )

        for views, _, uq_idxs, mask_lab in train_loader:
            views = [v.to(device) for v in views]

            train_one_step(
                model=model,
                optimizer=optimizer,
                data=data,
                views=views,
                mask_lab=mask_lab,
                uq_idxs=uq_idxs,
                pos_idx_epoch=pos_idx_epoch,
                mask_confident=mask_confident,
                old_map=old_map,
                cfg=cfg,
                augmentor_drop_edge=train_loader.augmentor.drop_edge,
            )

        scheduler.step()

        val_metrics = evaluate_gcd_accuracy(
            model, data, data.mask_val_old, data.mask_val_new,
            old_classes, new_classes, old_map, new_map, cfg.tau_cls
        )
        test_metrics = evaluate_gcd_accuracy(
            model, data, data.mask_test_old, data.mask_test_new,
            old_classes, new_classes, old_map, new_map, cfg.tau_cls
        )

        current_acc = {
            "epoch": float(epoch),
            "old_acc": float(test_metrics["old_acc"]),
            "novel_acc": float(test_metrics["novel_acc"]),
            "all_acc": float(test_metrics["all_acc"]),
        }
        update_topk(top3_all, current_acc, key="all_acc", k=3)

        log_msg = (
            f"[Epoch {epoch:03d}/{cfg.epochs}] "
        )
        
        log_msg += (
            f"| val: Old={val_metrics['old_acc']:.4f} New={val_metrics['novel_acc']:.4f} All={val_metrics['all_acc']:.4f} "
            f"| Test: Old={test_metrics['old_acc']:.4f} New={test_metrics['novel_acc']:.4f} All={test_metrics['all_acc']:.4f}"
        )
        print(log_msg)

    if top3_all:
        top_str = "; ".join(
            [
                f"#{i+1} Ep{int(r['epoch'])}: {r['old_acc']*100:.2f}/{r['novel_acc']*100:.2f}/{r['all_acc']*100:.2f}"
                for i, r in enumerate(top3_all)
            ]
        )
        print(f"\n\n=== Top3(all_acc): {top_str} ===\n\n")
    else:
        print("\n=== Top3(all_acc): no records ===")

if __name__ == "__main__":
    main()
