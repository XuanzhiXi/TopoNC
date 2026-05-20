import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCN2Conv
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Tuple

from data_loader import get_gcd_data

class GCNClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes,
        num_layers=2,
        dropout=0.5,
        gcn2_alpha: float = 0.1,
        gcn2_theta: float = 0.5,
        gcn2_shared_weights: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.gcn2_alpha = float(gcn2_alpha)
        self.gcn2_theta = float(gcn2_theta)
        self.gcn2_shared_weights = bool(gcn2_shared_weights)
        
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

        for i in range(num_layers):
            self.layers.append(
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
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x
        for conv in self.layers:
            x = conv(x, x0, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.classifier(x)
        return x  # Logits

def entropy_loss(logits):
    probs = F.softmax(logits, dim=1)
    log_probs = F.log_softmax(logits, dim=1)
    entropy = -torch.sum(probs * log_probs, dim=1)
    return -entropy.mean()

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

@torch.no_grad()
def evaluate_preds(logits, y_tensor, mask, old_classes, num_classes):
    device = y_tensor.device
    pred_idx_all = logits.argmax(dim=1) # [N]
    
    old_map, new_map, _ = _build_class_maps(num_classes, old_classes)
    old_map = old_map.to(device)
    new_map = new_map.to(device)
    
    k_old = len(old_classes)
    k_total = int(num_classes)
    
    y_cpu = y_tensor.detach().cpu().numpy()
    mask_cpu = mask.detach().cpu().numpy().astype(bool)
    old_set = set(old_classes)
    
    mask_old_np = mask_cpu & np.isin(y_cpu, list(old_set))
    mask_new_np = mask_cpu & (~np.isin(y_cpu, list(old_set)))
    
    mask_old = torch.from_numpy(mask_old_np).to(device)
    mask_new = torch.from_numpy(mask_new_np).to(device)
    
    results = {}

    y_true_global = torch.full_like(y_tensor, -1, dtype=torch.long)
    if mask_old.any():
        y_true_global[mask_old] = old_map[y_tensor[mask_old].long()]
    if mask_new.any():
        y_true_global[mask_new] = new_map[y_tensor[mask_new].long()] + int(k_old)
        
    valid_mask = y_true_global >= 0
    
    if valid_mask.any():
        y_p = pred_idx_all[valid_mask]
        y_t = y_true_global[valid_mask]
        
        conf_mat = torch.zeros((k_total, k_total), dtype=torch.long, device=device)
        conf_mat.index_put_((y_p, y_t), torch.ones_like(y_p, dtype=torch.long), accumulate=True)
        
        C_mat = conf_mat.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C_mat.max() - C_mat)
        
        map_tensor = torch.full((k_total,), -1, device=device, dtype=torch.long)
        map_tensor[torch.tensor(row_ind, device=device)] = torch.tensor(col_ind, device=device)
        
        y_pred_aligned = map_tensor[y_p]
        correct_vec = (y_pred_aligned == y_t)
        
        is_old = y_t < k_old
        is_new = ~is_old
        
        results['all_acc'] = correct_vec.float().mean().item()
        results['old_acc'] = correct_vec[is_old].float().mean().item() if is_old.any() else 0.0
        results['new_acc'] = correct_vec[is_new].float().mean().item() if is_new.any() else 0.0
    else:
        results.update({'all_acc': 0.0, 'old_acc': 0.0, 'new_acc': 0.0})

    return results

def update_topk(topk: List[Dict[str, float]], record: Dict[str, float], key: str, k: int = 3) -> None:
    topk.append(record)
    topk.sort(key=lambda x: x[key], reverse=True)
    if len(topk) > k:
        del topk[k:]

def main():
    parser = argparse.ArgumentParser(description="GCN Baseline for GCD (CE + Entropy Regularization)")
    parser.add_argument("--dataset", type=str, default="Cora", help="Dataset name")
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--prop_train_labels", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    
    parser.add_argument("--w_ce", type=float, default=0.35, help="Weight for Cross-Entropy Loss")
    parser.add_argument("--w_er", type=float, default=2.6, help="Weight for Entropy Regularization Loss")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--config", type=str, default="configs.json", help="Path to JSON config")
    parser.add_argument("--gcn2_alpha", type=float, default=0.1)
    parser.add_argument("--gcn2_theta", type=float, default=0.5)
    parser.add_argument("--gcn2_shared_weights", type=bool, default=True)
    
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            config_data = json.load(f)
        if args.dataset in config_data:
            print(f"[*] Loading config for {args.dataset}")
            for k, v in config_data[args.dataset].items():
                if hasattr(args, k):
                    setattr(args, k, v)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Running GCN Baseline on {args.dataset} (Device: {device})")

    _, data, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=0.0, aug_pf=0.0 # No augmentation needed for baseline
    )
    data = data.to(device)
    
    num_classes = info['num_classes']
    old_classes = info['old_classes']
    
    print(f"Classes: Total={num_classes}, Old={len(old_classes)}")

    old_map, new_map, new_classes = _build_class_maps(num_classes, old_classes)
    old_map = old_map.to(device)
    
    model = GCNClassifier(
        input_dim=data.x.shape[1],
        hidden_dim=args.hidden_dim,
        num_classes=num_classes, 
        num_layers=args.num_layers,
        dropout=args.dropout,
        gcn2_alpha=args.gcn2_alpha,
        gcn2_theta=args.gcn2_theta,
        gcn2_shared_weights=args.gcn2_shared_weights,
    ).to(device)
    
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    top3_all: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        logits = model(data.x, data.edge_index)
        
        labels_true = data.y[data.mask_labeled]
        labels_mapped = old_map[labels_true.long()]
        
        l_ce = F.cross_entropy(logits[data.mask_labeled], labels_mapped)
        
        l_er = entropy_loss(logits)
        
        loss = args.w_ce * l_ce + args.w_er * l_er
        
        loss.backward()
        optimizer.step()
        
        model.eval()
        logits_eval = model(data.x, data.edge_index)
        res = evaluate_preds(logits_eval, data.y, data.test_mask, old_classes, num_classes)

        current_test = {
            "epoch": float(epoch),
            "old_acc": float(res.get("old_acc", 0.0)),
            "novel_acc": float(res.get("new_acc", 0.0)),
            "all_acc": float(res.get("all_acc", 0.0)),
        }
        update_topk(top3_all, current_test, key="all_acc", k=3)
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
    main()
