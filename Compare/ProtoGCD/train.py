import argparse
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv
from scipy.optimize import linear_sum_assignment
from typing import Dict, List

from data_loader import get_gcd_data, GraphAugmentor

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_topk(topk: List[Dict[str, float]], record: Dict[str, float], key: str, k: int = 3) -> None:
    topk.append(record)
    topk.sort(key=lambda x: x[key], reverse=True)
    if len(topk) > k:
        del topk[k:]


def build_old_class_map(num_classes: int, old_classes: List[int], device: torch.device) -> torch.Tensor:
    m = torch.full((num_classes,), -1, device=device, dtype=torch.long)
    old = torch.tensor(old_classes, device=device, dtype=torch.long)
    for i, c in enumerate(old):
        m[c] = i
    return m


def build_new_class_map(num_classes: int, new_classes: List[int], device: torch.device) -> torch.Tensor:
    m = torch.full((num_classes,), -1, device=device, dtype=torch.long)
    new = torch.tensor(new_classes, device=device, dtype=torch.long)
    for i, c in enumerate(new):
        m[c] = i
    return m


class ProtoGCD_GCN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, feat_dim: int, num_classes: int, num_old: int, dropout: float = 0.5):
        super().__init__()
        self.k_total = int(num_classes)
        self.k_old = int(num_old)

        self.gcn2_alpha = 0.1
        self.gcn2_theta = 0.5
        self.gcn2_shared_weights = True

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gcn2_1 = GCN2Conv(
            channels=hidden_dim,
            alpha=self.gcn2_alpha,
            theta=self.gcn2_theta,
            layer=1,
            shared_weights=self.gcn2_shared_weights,
            normalize=True,
        )
        self.gcn2_2 = GCN2Conv(
            channels=hidden_dim,
            alpha=self.gcn2_alpha,
            theta=self.gcn2_theta,
            layer=2,
            shared_weights=self.gcn2_shared_weights,
            normalize=True,
        )
        self.feat_proj = nn.Linear(hidden_dim, feat_dim)
        self.dropout = float(dropout)

        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feat_dim),
        )

        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.orthogonal_(self.prototypes)
        with torch.no_grad():
            self.prototypes.data = F.normalize(self.prototypes.data, dim=1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        x = self.input_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x
        x = self.gcn2_1(x, x0, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gcn2_2(x, x0, edge_index)
        x = self.feat_proj(x)

        z = F.normalize(x, dim=1)
        h = self.proj_head(z)
        h = F.normalize(h, dim=1)
        protos = F.normalize(self.prototypes, dim=1)
        return z, h, protos


class ProtoGCDLoss(nn.Module):
    def __init__(self, args, num_classes: int):
        super().__init__()
        self.args = args
        self.num_classes = int(num_classes)

        self.tau_con = 0.07
        self.tau_cls = 0.1
        self.tau_sharp = 0.05

    def forward(self, z1, z2, h1, h2, protos, y, masks: Dict[str, torch.Tensor], epoch: int, old_map: torch.Tensor):
        device = z1.device
        N = z1.size(0)

        perm_all = torch.randperm(N, device=device)
        idx_sample = perm_all[: min(self.args.sample_size, N)]
        loss_simclr = self.info_nce_loss(h1[idx_sample], h2[idx_sample])

        idx_labeled = torch.where(masks["mask_labeled"])[0]
        if idx_labeled.numel() > 0:
            if idx_labeled.numel() > self.args.sample_size:
                idx_sup = idx_labeled[torch.randperm(idx_labeled.numel(), device=device)[: self.args.sample_size]]
            else:
                idx_sup = idx_labeled
            sup_labels = old_map[y[idx_sup]].long()
            loss_supcon = self.supcon_loss(h1[idx_sup], h2[idx_sup], sup_labels)
        else:
            loss_supcon = h1.new_tensor(0.0)

        loss_con = (1 - self.args.sup_weight) * loss_simclr + self.args.sup_weight * loss_supcon

        logits1 = torch.mm(z1, protos.t()) / self.tau_cls
        logits2 = torch.mm(z2, protos.t()) / self.tau_cls
        probs1 = F.softmax(logits1, dim=1)
        probs2 = F.softmax(logits2, dim=1)

        labeled_mask = masks["mask_labeled"]
        if labeled_mask.any():
            y_mapped = old_map[y]
            loss_sup = (F.cross_entropy(logits1[labeled_mask], y_mapped[labeled_mask]) + F.cross_entropy(logits2[labeled_mask], y_mapped[labeled_mask])) / 2
        else:
            loss_sup = logits1.new_tensor(0.0)

        unlabeled_mask = masks["mask_unlabeled_all"]
        idx_unlabeled = torch.where(unlabeled_mask)[0]
        if idx_unlabeled.numel() > 0:
            curr_r = min(1.0, max(0.0, float(epoch) / float(self.args.rampup_epoch)))
            loss_dapl = (self.dapl_loss(probs1[idx_unlabeled], probs2[idx_unlabeled], protos, z1[idx_unlabeled], curr_r) + self.dapl_loss(probs2[idx_unlabeled], probs1[idx_unlabeled], protos, z2[idx_unlabeled], curr_r)) / 2
        else:
            loss_dapl = logits1.new_tensor(0.0)

        loss_cls = (1 - self.args.sup_weight) * loss_dapl + self.args.sup_weight * loss_sup

        if idx_unlabeled.numel() > 0:
            mean_prob = (probs1[idx_unlabeled] + probs2[idx_unlabeled]) / 2
            marginal_prob = mean_prob.mean(dim=0)
            loss_ent = -(marginal_prob * torch.log(marginal_prob + 1e-7)).sum()
        else:
            loss_ent = logits1.new_tensor(0.0)

        proto_sim = torch.mm(protos, protos.t())
        K = proto_sim.size(0)
        diag = torch.eye(K, device=device, dtype=torch.bool)
        proto_sim = proto_sim.masked_fill(diag, -9e15)
        tau_sep = 0.1
        lse = torch.logsumexp(proto_sim / tau_sep, dim=1)
        denom = torch.log(torch.tensor(max(K - 1, 1), device=device, dtype=proto_sim.dtype))
        loss_sep = (lse - denom).mean()

        total_loss = loss_con + loss_cls - self.args.lambda_ent * loss_ent + self.args.lambda_sep * loss_sep
        return total_loss

    def info_nce_loss(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        B = h1.size(0)
        if B == 0:
            return h1.new_tensor(0.0)
        h = torch.cat([h1, h2], dim=0)  # [2B, D]
        sim = torch.mm(h, h.t()) / self.tau_con
        self_mask = torch.eye(2 * B, device=h.device, dtype=torch.bool)
        sim = sim.masked_fill(self_mask, -9e15)
        target = torch.arange(B, device=h.device)
        target = torch.cat([target + B, target], dim=0)
        return F.cross_entropy(sim, target)

    def supcon_loss(self, h1: torch.Tensor, h2: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if h1.numel() == 0:
            return h1.new_tensor(0.0)
        B = h1.size(0)
        feats = torch.cat([h1, h2], dim=0)
        feats = F.normalize(feats, dim=1)
        labels = labels.view(-1).long()
        labels = torch.cat([labels, labels], dim=0)  # [2B]

        sim = torch.mm(feats, feats.t()) / self.tau_con
        self_mask = torch.eye(2 * B, device=sim.device, dtype=torch.bool)
        sim = sim.masked_fill(self_mask, -9e15)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        pos_mask = (labels.view(-1, 1) == labels.view(1, -1)) & (~self_mask)
        pos_cnt = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(pos_mask.float() * log_prob).sum(dim=1) / pos_cnt
        return loss.mean()

    def dapl_loss(self, probs_src: torch.Tensor, probs_tgt: torch.Tensor, protos: torch.Tensor, z_src: torch.Tensor, r: float) -> torch.Tensor:
        with torch.no_grad():
            sims = torch.mm(z_src, protos.t())
            top2, _ = sims.topk(2, dim=1)
            conf = torch.exp((top2[:, 0] - top2[:, 1]) / self.tau_cls)
            threshold = torch.quantile(conf, 1 - r)
            hard_mask = conf >= threshold

            hard_labels = probs_src.argmax(dim=1)
            hard_onehot = F.one_hot(hard_labels, num_classes=self.num_classes).float()

            p_sharp = probs_src ** (1 / self.tau_sharp)
            p_sharp = p_sharp / p_sharp.sum(dim=1, keepdim=True)

            pseudo = torch.where(hard_mask.unsqueeze(1), hard_onehot, p_sharp)

        return -(pseudo * torch.log(probs_tgt + 1e-7)).sum(dim=1).mean()


@torch.no_grad()
def evaluate_all_metrics(model: ProtoGCD_GCN, data, mask_eval: torch.Tensor, old_classes: List[int], new_classes: List[int], old_map: torch.Tensor, new_map: torch.Tensor):
    model.eval()

    z, _, protos = model(data.x, data.edge_index)
    logits = torch.mm(z, protos.t())
    y_pred_all = logits.argmax(dim=1)

    y_true = data.y[mask_eval]
    y_pred = y_pred_all[mask_eval]
    if y_true.numel() == 0:
        return {}

    k_total = model.k_total
    k_old = model.k_old
    device = y_true.device

    y_true_global = torch.full_like(y_true, -1, dtype=torch.long)

    old_set = torch.tensor(old_classes, device=device, dtype=torch.long)
    mask_old_sub = torch.isin(y_true, old_set)
    mask_new_sub = ~mask_old_sub

    if mask_old_sub.any():
        y_true_global[mask_old_sub] = old_map[y_true[mask_old_sub]]
    if mask_new_sub.any():
        y_true_global[mask_new_sub] = new_map[y_true[mask_new_sub]] + k_old

    valid = y_true_global >= 0
    y_true_global = y_true_global[valid]
    y_pred = y_pred[valid]
    mask_old_sub = mask_old_sub[valid]
    mask_new_sub = mask_new_sub[valid]

    if y_true_global.numel() == 0:
        return {}

    def _hungarian_acc(y_t: torch.Tensor, y_p: torch.Tensor):
        conf = torch.zeros((k_total, k_total), dtype=torch.long, device=device)
        conf.index_put_((y_p.long(), y_t.long()), torch.ones_like(y_p, dtype=torch.long), accumulate=True)
        C = conf.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C.max() - C)
        acc = C[row_ind, col_ind].sum() / int(y_t.numel())
        best_map = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
        return acc, best_map

    acc_all, best_map = _hungarian_acc(y_true_global, y_pred)

    map_tensor = torch.arange(k_total, device=device)
    for p_id, t_id in best_map.items():
        map_tensor[p_id] = t_id
    y_pred_aligned = map_tensor[y_pred]

    acc_old = (y_pred_aligned[mask_old_sub] == y_true_global[mask_old_sub]).float().mean().item() if mask_old_sub.any() else 0.0
    acc_novel = (y_pred_aligned[mask_new_sub] == y_true_global[mask_new_sub]).float().mean().item() if mask_new_sub.any() else 0.0

    return {
        "all_acc": float(acc_all),
        "old_acc": float(acc_old),
        "novel_acc": float(acc_novel),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="ProtoGCD for Graph")
    parser.add_argument("--config", type=str, default="configs.json")
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--dataset", type=str, default="Cora")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--feat_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--aug_pe", type=float, default=0.2)
    parser.add_argument("--aug_pf", type=float, default=0.2)
    parser.add_argument("--sample_size", type=int, default=4096)
    parser.add_argument("--sup_weight", type=float, default=0.35)
    parser.add_argument("--lambda_ent", type=float, default=1.0)
    parser.add_argument("--lambda_sep", type=float, default=0.1)
    parser.add_argument("--rampup_epoch", type=int, default=50)
    parser.add_argument("--eval_step", type=int, default=5)
    return parser.parse_args()


def load_config(args):
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = json.load(f)
        if args.dataset in cfg:
            print(f"[*] Loading config for {args.dataset}")
            for k, v in cfg[args.dataset].items():
                setattr(args, k, v)
    return args


def train_protogcd():
    args = load_config(parse_args())

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    _, data, info = get_gcd_data(args.dataset, root=args.root, aug_pe=args.aug_pe, aug_pf=args.aug_pf)
    data = data.to(device)

    masks = {
        "mask_labeled": data.mask_labeled.to(device),
        "mask_unlabeled_all": data.mask_unlabeled_all.to(device),
    }

    old_map = build_old_class_map(info["num_classes"], info["old_classes"], device)
    new_map = build_new_class_map(info["num_classes"], info["new_classes"], device)

    model = ProtoGCD_GCN(
        input_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        feat_dim=args.feat_dim,
        num_classes=info["num_classes"],
        num_old=info["num_old"],
        dropout=args.dropout,
    ).to(device)

    criterion = ProtoGCDLoss(args, num_classes=info["num_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    augmenter = GraphAugmentor(pe=args.aug_pe, pf=args.aug_pf)
    top3_all = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        x1 = augmenter.mask_feature(data.x.clone())
        x2 = augmenter.mask_feature(data.x.clone())
        e1 = augmenter.drop_edge(data.edge_index)
        e2 = augmenter.drop_edge(data.edge_index)

        z1, h1, protos1 = model(x1, e1)
        z2, h2, protos2 = model(x2, e2)

        protos = F.normalize((protos1 + protos2) / 2, dim=1)

        loss = criterion(z1, z2, h1, h2, protos, data.y, masks, epoch, old_map)
        loss.backward()
        optimizer.step()

        mask_eval = data.mask_test_old | data.mask_test_new
        metrics = evaluate_all_metrics(model, data, mask_eval, info["old_classes"], info["new_classes"], old_map, new_map)
        if metrics:
            update_topk(top3_all, {
                'epoch': float(epoch),
                'all_acc': float(metrics.get('all_acc', 0.0)),
                'old_acc': float(metrics.get('old_acc', 0.0)),
                'novel_acc': float(metrics.get('novel_acc', 0.0))
            }, key='all_acc')
            print(
                f"Ep {epoch:03d} | Test ACC old/novel/all: "
                f"{metrics.get('old_acc', 0.0):.4f}/{metrics.get('novel_acc', 0.0):.4f}/{metrics.get('all_acc', 0.0):.4f}"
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
    train_protogcd()
