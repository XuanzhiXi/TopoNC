import os
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv
from scipy.optimize import linear_sum_assignment

from data_loader import get_gcd_data, GraphAugmentor

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def update_topk(topk: list, record: dict, key: str, k: int = 3) -> None:
    topk.append(record)
    topk.sort(key=lambda x: x[key], reverse=True)
    if len(topk) > k:
        del topk[k:]


class GCNEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        layers=2,
        dropout=0.5,
        gcn2_alpha: float = 0.1,
        gcn2_theta: float = 0.5,
        gcn2_shared_weights: bool = True,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        self.activation = nn.ReLU()
        self.gcn2_alpha = float(gcn2_alpha)
        self.gcn2_theta = float(gcn2_theta)
        self.gcn2_shared_weights = bool(gcn2_shared_weights)

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        for i in range(layers):
            self.convs.append(
                GCN2Conv(
                    channels=hidden_dim,
                    alpha=self.gcn2_alpha,
                    theta=self.gcn2_theta,
                    layer=i + 1,
                    shared_weights=self.gcn2_shared_weights,
                    normalize=True,
                )
            )

    def forward(self, x, edge_index):
        x = self.input_proj(x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x


class MLPClassifier(nn.Module):
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, z):
        return self.net(z)


class SWIRLModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, layers=2, dropout=0.5, K=None):
        super().__init__()
        self.encoder = GCNEncoder(input_dim, hidden_dim, layers, dropout)
        self.classifier = MLPClassifier(hidden_dim, num_classes)

        self.K = K if K is not None else num_classes * 2
        self.hidden_dim = hidden_dim

        self.register_buffer("prototypes", torch.zeros(self.K, hidden_dim))
        nn.init.xavier_uniform_(self.prototypes)

    def forward(self, x, edge_index):
        z = self.encoder(x, edge_index)
        logits = self.classifier(z)
        return z, logits


@torch.no_grad()
def run_ss_km(
    z: torch.Tensor,
    labels: torch.Tensor,
    mask_labeled: torch.Tensor,
    num_old_classes: int,
    K: int,
    max_iter: int = 20,
    tol: float = 1e-4,
):
    device = z.device
    N, d = z.size(0), z.size(1)

    prototypes = torch.zeros(K, d, device=device)

    for c in range(num_old_classes):
        c_mask = mask_labeled & (labels == c)
        if c_mask.any():
            prototypes[c] = z[c_mask].mean(dim=0)
        else:
            prototypes[c] = torch.randn(d, device=device)

    unlabeled_idx = (~mask_labeled).nonzero(as_tuple=False).view(-1)
    n_new_prototypes = K - num_old_classes

    if n_new_prototypes > 0:
        if unlabeled_idx.numel() >= n_new_prototypes:
            perm = torch.randperm(unlabeled_idx.numel(), device=device)
            sampled_idx = unlabeled_idx[perm[:n_new_prototypes]]
            prototypes[num_old_classes:] = z[sampled_idx]
        else:
            prototypes[num_old_classes:] = torch.randn(n_new_prototypes, d, device=device)

    assignments = torch.zeros(N, dtype=torch.long, device=device)

    for _ in range(max_iter):
        old_prototypes = prototypes.clone()

        z_norm = F.normalize(z, dim=1)
        p_norm = F.normalize(prototypes, dim=1)
        sim = torch.mm(z_norm, p_norm.t())

        current_assignments = sim.argmax(dim=1)

        if mask_labeled.any():
            current_assignments[mask_labeled] = labels[mask_labeled]

        zeros = torch.zeros(K, d, device=device)
        zeros.index_add_(0, current_assignments, z)
        cluster_counts = torch.bincount(current_assignments, minlength=K).float().view(-1, 1)
        prototypes = zeros / (cluster_counts + 1e-6)

        diff = (prototypes - old_prototypes).norm().item()
        assignments = current_assignments
        if diff < tol:
            break

    return prototypes, assignments


class SWIRLLoss(nn.Module):
    def __init__(self, alpha1, alpha2, beta1, tau_nce, tau_swirl, t_levels, s_repulsion: float):
        super().__init__()
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.beta1 = beta1
        self.tau_nce = tau_nce
        self.tau_swirl = tau_swirl
        self.s_repulsion = float(s_repulsion)
        self.register_buffer("t_levels", torch.tensor(t_levels, dtype=torch.float32))

    def compute_t_matrix(self, assignments: torch.Tensor, num_old_classes: int, K: int) -> torch.Tensor:
        device = assignments.device
        N = assignments.size(0)

        s_i = assignments.unsqueeze(1)  # [N,1]
        k_idx = torch.arange(K, device=device).unsqueeze(0)  # [1,K]

        s_is_old = s_i < num_old_classes
        k_is_old = k_idx < num_old_classes
        is_same = (s_i == k_idx)

        T = torch.zeros((N, K), device=device, dtype=torch.float32)

        mask_c1 = s_is_old & k_is_old & (~is_same)
        T[mask_c1] = self.t_levels[0]

        mask_c2 = (~s_is_old) & (~k_is_old) & (~is_same)
        T[mask_c2] = self.t_levels[1]

        mask_c3 = s_is_old & (~k_is_old)
        T[mask_c3] = self.t_levels[2]

        mask_c4 = (~s_is_old) & k_is_old
        T[mask_c4] = self.t_levels[3]

        mask_c5 = (~s_is_old) & is_same
        T[mask_c5] = self.t_levels[4]

        mask_c6 = s_is_old & is_same
        T[mask_c6] = self.t_levels[5]

        return T

    def calc_info_nce(self, z1, z2):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        sim_11 = torch.matmul(z1, z1.t()) / self.tau_nce
        sim_22 = torch.matmul(z2, z2.t()) / self.tau_nce
        sim_12 = torch.matmul(z1, z2.t()) / self.tau_nce

        mask = torch.eye(z1.size(0), device=z1.device, dtype=torch.bool)
        sim_11.masked_fill_(mask, -9e15)
        sim_22.masked_fill_(mask, -9e15)

        pos_1 = torch.diag(sim_12)
        pos_2 = torch.diag(sim_12)

        def nce_loss(pos, neg1, neg2):
            exp_pos = torch.exp(pos)
            exp_neg = torch.exp(neg1).sum(dim=1) + torch.exp(neg2).sum(dim=1)
            return -torch.log(exp_pos / (exp_neg + 1e-9)).mean()

        l1 = nce_loss(pos_1, sim_11, sim_12)
        l2 = nce_loss(pos_2, sim_22, sim_12.t())
        return (l1 + l2) / 2

    def calc_swirl(self, z: torch.Tensor, prototypes: torch.Tensor, T: torch.Tensor, assignments: torch.Tensor):
        z_norm = F.normalize(z, dim=1)
        p_norm = F.normalize(prototypes, dim=1)

        sim = torch.mm(z_norm, p_norm.t())
        D = (1.0 - sim).clamp(min=0.0)

        log_r = T * self.s_repulsion * D
        logits = log_r - (D / self.tau_swirl)

        return F.cross_entropy(logits, assignments)

    def forward(self, z1, z2, logits_raw, labels, mask_labeled, prototypes, assignments, num_old_classes, sample_idx=None):
        if mask_labeled.any():
            loss_ce = F.cross_entropy(logits_raw[mask_labeled], labels[mask_labeled])
        else:
            loss_ce = torch.tensor(0.0, device=z1.device)

        probs = F.softmax(logits_raw, dim=1)
        mean_prob = probs.mean(dim=0)
        loss_er = (mean_prob * torch.log(mean_prob + 1e-7)).sum()
        if sample_idx is not None:
            z1_core = z1[sample_idx]
            z2_core = z2[sample_idx]
            assign_core = assignments[sample_idx]
        else:
            z1_core = z1
            z2_core = z2
            assign_core = assignments

        loss_nce = self.calc_info_nce(z1_core, z2_core)

        T = self.compute_t_matrix(assign_core, num_old_classes, prototypes.size(0))
        loss_swirl = self.calc_swirl(z1_core, prototypes, T, assign_core) + \
                     self.calc_swirl(z2_core, prototypes, T, assign_core)

        total_loss = (1 - self.alpha2) * (loss_nce + self.beta1 * loss_swirl + self.alpha1 * loss_er) + self.alpha2 * loss_ce

        return total_loss, {
            "loss": total_loss.item(),
            "ce": loss_ce.item(),
            "er": loss_er.item(),
            "nce": loss_nce.item(),
            "swirl": loss_swirl.item(),
        }


@torch.no_grad()
def evaluate_swirl(model, data, mask, num_old_classes, num_classes):
    model.eval()

    _, logits = model(data.x, data.edge_index)
    preds = logits.argmax(dim=1)

    if not mask.any():
        return {}

    y_true = data.y[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()

    D = max(int(y_pred.max()), int(y_true.max())) + 1
    D = max(D, num_classes)

    confusion = np.zeros((D, D), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        confusion[p, t] += 1

    row_ind, col_ind = linear_sum_assignment(confusion.max() - confusion)
    match_map = {r: c for r, c in zip(row_ind, col_ind)}

    mapped_preds = np.array([match_map.get(p, -1) for p in y_pred])
    acc_all = (mapped_preds == y_true).mean()

    is_old = (y_true < num_old_classes)
    is_new = ~is_old

    acc_old = (mapped_preds[is_old] == y_true[is_old]).mean() if is_old.any() else 0.0
    acc_new = (mapped_preds[is_new] == y_true[is_new]).mean() if is_new.any() else 0.0

    return {
        "all_acc": float(acc_all),
        "old_acc": float(acc_old),
        "new_acc": float(acc_new),
    }


def _assert_no_label_leakage(data, num_old: int):
    if not hasattr(data, "mask_labeled"):
        raise AttributeError("data.mask_labeled is required for GGCD setting")

    if data.mask_labeled.any():
        if not (data.y[data.mask_labeled] < num_old).all():
            raise ValueError(
                "mask_labeled contains labels >= num_old. "
                "This usually means label remapping has not been applied."
            )

    if hasattr(data, "val_mask") and (data.mask_labeled & data.val_mask).any():
        raise ValueError("mask_labeled overlaps with val_mask (potential validation-label leakage)")
    if hasattr(data, "test_mask") and (data.mask_labeled & data.test_mask).any():
        raise ValueError("mask_labeled overlaps with test_mask (potential test-label leakage)")


def _remap_labels_for_parametric_slots(data, old_classes, new_classes):
    device = data.y.device
    num_old = len(old_classes)

    old_map = {int(c): i for i, c in enumerate(old_classes)}
    new_map = {int(c): i for i, c in enumerate(new_classes)}

    y = data.y.detach().clone()

    num_classes = int(y.max().item()) + 1
    table = torch.full((num_classes,), -1, dtype=torch.long, device=device)
    for c, idx in old_map.items():
        table[c] = idx
    for c, idx in new_map.items():
        table[c] = num_old + idx

    y_remap = table[y]
    if (y_remap < 0).any():
        bad = torch.unique(y[y_remap < 0]).tolist()
        raise ValueError(f"Label remap failed, unknown class ids in y: {bad}")

    data.y = y_remap
    return {"old_map": old_map, "new_map": new_map}


def train_swirl(args):
    train_loader, data, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
    )

    old_classes = info["old_classes"]
    new_classes = info["new_classes"]
    _remap_labels_for_parametric_slots(data, old_classes, new_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    augmentor = GraphAugmentor(pe=args.aug_pe, pf=args.aug_pf)

    num_classes = info["num_classes"]
    num_old = info["num_old"]

    _assert_no_label_leakage(data, num_old)

    K = args.K if args.K > 0 else num_classes

    print(f"[*] Training SWIRL on {args.dataset}")
    print(f"    Num Classes: {num_classes}, Old: {num_old}, K: {K}")
    print(f"    Config: beta1={args.beta_1}, alpha1={args.alpha_1}, alpha2={args.alpha_2}, update={args.update_interval}")
    print(f"    Batch Size: {args.batch_size} (0 means full graph)")
    print(f"    SWIRL: tau_swirl={args.tau_swirl}, s_repulsion={args.s_repulsion}, t_levels={args.t_levels}")

    model = SWIRLModel(
        input_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        layers=args.layers,
        dropout=args.dropout,
        K=K
    ).to(device)

    criterion = SWIRLLoss(
        alpha1=args.alpha_1,
        alpha2=args.alpha_2,
        beta1=args.beta_1,
        tau_nce=args.tau_nce,
        tau_swirl=args.tau_swirl,
        t_levels=args.t_levels,
        s_repulsion=args.s_repulsion,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    top3_all = []

    model.train()
    for epoch in range(1, args.epochs + 1):
        batch_data = next(iter(train_loader))
        views, _, _, _ = batch_data
        view1_x = views[0].to(device)
        view2_x = views[1].to(device)

        edge_index_1 = augmentor.drop_edge(data.edge_index).to(device)
        edge_index_2 = augmentor.drop_edge(data.edge_index).to(device)

        z1, _ = model(view1_x, edge_index_1)
        z2, _ = model(view2_x, edge_index_2)

        _, logits_raw = model(data.x, data.edge_index)

        if epoch % args.update_interval == 0:
            z_avg = (z1.detach() + z2.detach()) / 2
            prototypes, assignments = run_ss_km(
                z_avg,
                data.y,
                data.mask_labeled,
                num_old,
                K,
                max_iter=args.sskm_max_iter,
                tol=args.sskm_tol,
            )
            model.prototypes.data.copy_(prototypes)
            current_assignments = assignments
        else:
            if not hasattr(model, "cached_assignments"):
                z_avg = (z1.detach() + z2.detach()) / 2
                p, a = run_ss_km(
                    z_avg,
                    data.y,
                    data.mask_labeled,
                    num_old,
                    K,
                    max_iter=args.sskm_max_iter,
                    tol=args.sskm_tol,
                )
                model.prototypes.data.copy_(p)
                model.cached_assignments = a
            current_assignments = model.cached_assignments

        model.cached_assignments = current_assignments

        sample_idx = None
        if args.batch_size > 0 and args.batch_size < data.num_nodes:
            sample_idx = torch.randperm(data.num_nodes, device=device)[:args.batch_size]

        loss, _ = criterion(
            z1,
            z2,
            logits_raw,
            data.y,
            data.mask_labeled,
            model.prototypes,
            current_assignments,
            num_old,
            sample_idx=sample_idx,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        test_res = evaluate_swirl(model, data, data.test_mask, num_old, num_classes)

        current_test = {
            "epoch": float(epoch),
            "old_acc": float(test_res.get("old_acc", 0.0)),
            "novel_acc": float(test_res.get("new_acc", 0.0)),
            "all_acc": float(test_res.get("all_acc", 0.0)),
        }

        update_topk(top3_all, current_test, key="all_acc")
        print(
            f"Ep {epoch:03d} | Test ACC old/novel/all: "
            f"{current_test['old_acc']:.4f}/{current_test['novel_acc']:.4f}/{current_test['all_acc']:.4f}"
        )

        model.train()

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


def _parse_t_levels(s: str):
    parts = [p.strip() for p in s.split(",") if p.strip()]
    vals = [float(p) for p in parts]
    if len(vals) != 6:
        raise ValueError("--t_levels must provide exactly 6 comma-separated floats: t1,t2,t3,t4,t5,t6")
    return vals


def parse_args():
    parser = argparse.ArgumentParser(description="GGCD SWIRL Implementation (Eq.11 aligned)")

    parser.add_argument("--dataset", type=str, default="Cora")
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--aug_pe", type=float, default=0.2)
    parser.add_argument("--aug_pf", type=float, default=0.2)

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4096, help="Contrastive Loss Batch Size (0=Full)")
    parser.add_argument("--config", type=str, default="configs.json", help="Path to JSON config")

    parser.add_argument("--alpha_1", type=float, default=2.0, help="ER Loss Weight")
    parser.add_argument("--alpha_2", type=float, default=0.35, help="CE Loss Weight")
    parser.add_argument("--beta_1", type=float, default=20.0, help="SWIRL Loss Weight")
    parser.add_argument("--K", type=int, default=0, help="Num Prototypes (0=num_classes)")
    parser.add_argument("--tau_nce", type=float, default=0.2)
    parser.add_argument("--tau_swirl", type=float, default=1.0)

    parser.add_argument("--s_repulsion", type=float, default=1e-4, help="SWIRL repulsion force scale (s)")

    parser.add_argument(
        "--t_levels",
        type=_parse_t_levels,
        default=_parse_t_levels("1.6,1.5,1.4,1.3,1.2,1.1"),
        help="Comma-separated t-levels: t1,t2,t3,t4,t5,t6 (suggest t1>...>t6)",
    )

    parser.add_argument("--update_interval", type=int, default=5)
    parser.add_argument("--sskm_max_iter", type=int, default=20)
    parser.add_argument("--sskm_tol", type=float, default=1e-4)

    return parser.parse_args()


def main():
    args = parse_args()

    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            config_data = json.load(f)
        if args.dataset in config_data:
            print(f"[*] Loading config for {args.dataset}")
            for k, v in config_data[args.dataset].items():
                if hasattr(args, k):
                    setattr(args, k, v)

    set_seed(args.seed)
    train_swirl(args)


if __name__ == "__main__":
    main()
