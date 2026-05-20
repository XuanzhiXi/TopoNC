import argparse
import json
import os
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch_geometric.nn import GCN2Conv

try:
    from data_loader import get_gcd_data
except ImportError:
    raise ImportError("Make sure data_loader.py exists in the current baseline directory.")


class SimGCD_GNN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_layers=3, dropout=0.5):
        super(SimGCD_GNN, self).__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.gcn2_alpha = 0.1
        self.gcn2_theta = 0.5
        self.gcn2_shared_weights = True

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        for i in range(num_layers):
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

        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.prototypes = nn.Parameter(torch.empty(num_classes, hidden_dim))
        nn.init.xavier_normal_(self.prototypes)
        
        self.k_total = num_classes
        self.k_old = 0  # Set after data loading.

    def forward_backbone(self, x, edge_index):
        x = self.input_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, x, edge_index):
        h = self.forward_backbone(x, edge_index)
        z = self.projector(h)
        
        h_norm = F.normalize(h, dim=1)
        c_norm = F.normalize(self.prototypes, dim=1)
        logits = torch.mm(h_norm, c_norm.t())
        
        return logits, z, h


class SimGCDLoss(nn.Module):
    def __init__(self, tau_sup=1.0, tau_self=0.07, tau_cls=0.1, lambda_sup=0.35):
        super(SimGCDLoss, self).__init__()
        self.tau_sup = tau_sup
        self.tau_self = tau_self
        self.tau_cls = tau_cls
        self.lambda_sup = lambda_sup
        self.tau_student = 0.1
        self.tau_teacher = 0.04
        self.entropy_weight = 5.0

    def info_nce_loss(self, z1, z2, temperature):
        batch_size = z1.shape[0]
        if batch_size <= 1:
            return torch.tensor(0.0, device=z1.device)

        z = torch.cat([z1, z2], dim=0)  # [2N, D]
        z = F.normalize(z, dim=1)

        sim = torch.matmul(z, z.t()) / temperature

        self_mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(self_mask, -9e15)

        pos_idx = torch.arange(2 * batch_size, device=z.device)
        pos_idx = (pos_idx + batch_size) % (2 * batch_size)

        loss = F.cross_entropy(sim, pos_idx)
        return loss

    def sup_con_loss(self, z1, z2, labels, temperature):
        features = torch.cat([z1.unsqueeze(1), z2.unsqueeze(1)], dim=1)
        batch_size = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(z1.device)
        
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_dot_contrast = torch.div(
            torch.matmul(contrast_feature, contrast_feature.T),
            temperature
        )
        
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        mask = mask.repeat(2, 2)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 
            1, 
            torch.arange(batch_size * 2).view(-1, 1).to(z1.device), 
            0
        )
        mask = mask * logits_mask
        
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-9)
        
        loss = -mean_log_prob_pos
        loss = loss.mean()
        return loss

    def forward(self, z1, z2, logits1, logits2, 
                mapped_y, mask_labeled, 
                idx_sup, idx_self, idx_dist=None):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        if idx_sup is not None and len(idx_sup) > 0:
            loss_sup = self.sup_con_loss(
                z1[idx_sup], z2[idx_sup], mapped_y[idx_sup], self.tau_sup
            )
        else:
            loss_sup = torch.tensor(0.0, device=z1.device)
            
        loss_self = self.info_nce_loss(z1[idx_self], z2[idx_self], self.tau_self)
        loss_rep = (1 - self.lambda_sup) * loss_self + self.lambda_sup * loss_sup
        
        if idx_sup is not None and len(idx_sup) > 0:
            l1_sup = logits1[idx_sup] / self.tau_cls
            l2_sup = logits2[idx_sup] / self.tau_cls
            loss_ce = (F.cross_entropy(l1_sup, mapped_y[idx_sup]) + 
                       F.cross_entropy(l2_sup, mapped_y[idx_sup])) / 2
        else:
            loss_ce = torch.tensor(0.0, device=z1.device)
            
        if idx_dist is None:
            l1_all, l2_all = logits1, logits2
        else:
            l1_all, l2_all = logits1[idx_dist], logits2[idx_dist]

        with torch.no_grad():
            q1 = F.softmax(l1_all / self.tau_teacher, dim=1)
            q2 = F.softmax(l2_all / self.tau_teacher, dim=1)
        
        log_p1 = F.log_softmax(l1_all / self.tau_student, dim=1)
        log_p2 = F.log_softmax(l2_all / self.tau_student, dim=1)
        
        loss_dist = -0.5 * (torch.mean(torch.sum(q2 * log_p1, dim=1)) + 
                            torch.mean(torch.sum(q1 * log_p2, dim=1)))
        
        probs_mean = (F.softmax(l1_all / self.tau_cls, dim=1) + 
                      F.softmax(l2_all / self.tau_cls, dim=1)) / 2
        p_bar = torch.mean(probs_mean, dim=0)
        loss_reg = torch.sum(p_bar * torch.log(p_bar + 1e-9))
        
        loss_cls = (1 - self.lambda_sup) * (loss_dist + self.entropy_weight * loss_reg) + self.lambda_sup * loss_ce
        return loss_rep + loss_cls


@torch.no_grad()
def evaluate_gcd_accuracy(
    logits, data, mask, mask_old, mask_new, 
    old_map, new_map, k_old
):
    y_pred = logits.argmax(dim=1)

    y_true_global = torch.full_like(data.y, -1, dtype=torch.long)

    if mask_old is not None and mask_old.any():
        y_true_global[mask_old] = old_map[data.y[mask_old].long()]
    
    if mask_new is not None and mask_new.any():
        y_true_global[mask_new] = new_map[data.y[mask_new].long()] + k_old

    valid_mask = mask & (y_true_global >= 0)
    
    if not valid_mask.any():
        return {"all_acc": 0.0, "old_acc": 0.0, "novel_acc": 0.0}

    y_pred_valid = y_pred[valid_mask]
    y_true_valid = y_true_global[valid_mask]

    num_classes = logits.shape[1]
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.long, device=logits.device)
    conf_mat.index_put_(
        (y_pred_valid, y_true_valid), 
        torch.ones_like(y_pred_valid, dtype=torch.long), 
        accumulate=True
    )
    
    C = conf_mat.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(C.max() - C)

    map_tensor = torch.full((num_classes,), -1, device=logits.device, dtype=torch.long)
    map_tensor[torch.tensor(row_ind, device=logits.device)] = torch.tensor(col_ind, device=logits.device)

    y_pred_aligned = map_tensor[y_pred_valid]
    correct_vec = (y_pred_aligned == y_true_valid)

    y_true_valid_cpu = y_true_valid
    is_old_sample = y_true_valid_cpu < k_old
    is_new_sample = ~is_old_sample

    def safe_mean(vec_mask):
        if not vec_mask.any():
            return 0.0
        return correct_vec[vec_mask].float().mean().item()

    acc_all = correct_vec.float().mean().item()
    acc_old = safe_mean(is_old_sample)
    acc_new = safe_mean(is_new_sample)

    return {
        "all_acc": acc_all,
        "old_acc": acc_old,
        "novel_acc": acc_new
    }

def update_topk(topk_list, current_record, sort_key):
    topk_list.append(current_record)
    topk_list.sort(key=lambda x: x[sort_key], reverse=True)
    if len(topk_list) > 3:
        topk_list.pop()

def get_class_maps(old_classes, new_classes, device):
    max_label = max(max(old_classes) if old_classes else 0, max(new_classes) if new_classes else 0)
    old_map = torch.full((max_label + 1,), -1, dtype=torch.long, device=device)
    new_map = torch.full((max_label + 1,), -1, dtype=torch.long, device=device)

    for i, c in enumerate(old_classes):
        old_map[c] = i
    for i, c in enumerate(new_classes):
        new_map[c] = i
        
    return old_map, new_map


def train_node_gcd():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora')
    parser.add_argument("--root", type=str, default="./dataset")
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--sample_size', type=int, default=4096)
    parser.add_argument('--dist_sample_size', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--config', type=str, default='configs.json')
    parser.add_argument('--aug_pe', type=float, default=0.2)
    parser.add_argument('--aug_pf', type=float, default=0.2)

    parser.add_argument('--teacher_temp_start', type=float, default=0.07)
    parser.add_argument('--teacher_temp_final', type=float, default=0.04)
    parser.add_argument('--teacher_warmup_epochs', type=int, default=30)
    args = parser.parse_args()

    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            cfg = json.load(f)
            if args.dataset in cfg:
                print(f"[*] Loading specific configs for dataset: {args.dataset}")
                for k, v in cfg[args.dataset].items():
                    setattr(args, k, v)
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, data, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
        sampling_seed=args.seed
    )
    
    for batch_data in train_loader:
        _, _, _, _ = batch_data

    data = data.to(device)
    
    old_classes = info['old_classes']
    new_classes = info['new_classes']
    num_old = len(old_classes)
    
    old_map, new_map = get_class_maps(old_classes, new_classes, device)

    mapped_y = torch.full_like(data.y, -1)
    mask_old_nodes = data.is_old_node
    if mask_old_nodes.any():
        mapped_y[mask_old_nodes] = old_map[data.y[mask_old_nodes].long()]

    model = SimGCD_GNN(
        in_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        num_classes=info['num_classes'],
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    model.k_old = num_old

    criterion = SimGCDLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    from data_loader import GraphAugmentor
    augmentor = GraphAugmentor(pe=args.aug_pe, pf=args.aug_pf)

    top3_all = []
    
    labeled_idxs = torch.nonzero(data.mask_labeled).squeeze()

    print(f"Start Training on {args.dataset}...")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        if args.teacher_warmup_epochs > 0 and epoch <= args.teacher_warmup_epochs:
            t = (epoch - 1) / max(1, args.teacher_warmup_epochs - 1)
            criterion.tau_teacher = args.teacher_temp_start + t * (args.teacher_temp_final - args.teacher_temp_start)
        else:
            criterion.tau_teacher = args.teacher_temp_final


        edge_index_1 = augmentor.drop_edge(data.edge_index)
        x_1 = augmentor.mask_feature(data.x)
        edge_index_2 = augmentor.drop_edge(data.edge_index)
        x_2 = augmentor.mask_feature(data.x)

        logits1, z1, _ = model(x_1, edge_index_1)
        logits2, z2, _ = model(x_2, edge_index_2)

        if len(labeled_idxs) > args.sample_size:
            perm = torch.randperm(len(labeled_idxs), device=device)[:args.sample_size]
            idx_sup = labeled_idxs[perm]
        else:
            idx_sup = labeled_idxs
        
        idx_self = torch.randperm(data.num_nodes, device=device)[:args.sample_size]
        
        if args.dist_sample_size >= data.num_nodes:
            idx_dist = None
        else:
            idx_dist = torch.randperm(data.num_nodes, device=device)[:args.dist_sample_size]

        loss = criterion(
            z1, z2, logits1, logits2,
            mapped_y, data.mask_labeled,
            idx_sup, idx_self, idx_dist
        )

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_eval, _, _ = model(data.x, data.edge_index)

            test_metrics = evaluate_gcd_accuracy(
                logits_eval, data, data.mask_test_new | data.mask_test_old,
                data.mask_test_old, data.mask_test_new,
                old_map, new_map, num_old
            )

        current_test = {
            "epoch": float(epoch),
            "all_acc": float(test_metrics.get('all_acc', 0.0)),
            "old_acc": float(test_metrics.get('old_acc', 0.0)),
            "novel_acc": float(test_metrics.get('novel_acc', 0.0))
        }
        update_topk(top3_all, current_test, "all_acc")

        print(
            f"Ep {epoch:03d} | Test ACC old/novel/all: "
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
    train_node_gcd()
