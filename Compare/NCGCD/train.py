import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from data_loader import get_gcd_data

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def update_topk(topk, record, key, k=3):
    topk.append(record)
    topk.sort(key=lambda x: x[key], reverse=True)
    if len(topk) > k:
        del topk[k:]

def get_simplex_etf(num_classes: int, feat_dim: int, device=None) -> torch.Tensor:
    k = int(num_classes)
    d = int(feat_dim)
    
    if d < k - 1:
        raise ValueError(f"Feature dimension d={d} must be >= num_classes - 1 ({k}-1) for Simplex ETF.")

    device = device if device is not None else torch.device("cpu")

    calc_dtype = torch.float64 
    
    eye = torch.eye(k, device=device, dtype=calc_dtype)
    ones = torch.ones((k, k), device=device, dtype=calc_dtype)
    p = eye - ones / k 

    q, _ = torch.linalg.qr(p, mode="reduced") 
    q = q[:, : (k - 1)]

    scale = (k / (k - 1)) ** 0.5
    m_sub = scale * q 

    if d > k - 1:
        m = F.pad(m_sub, (0, d - (k - 1)), "constant", 0)
    else:
        m = m_sub

    m = m.to(dtype=torch.float32)

    m = F.normalize(m, p=2, dim=1)
    
    return m

class NCGCDModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_channels, num_classes, 
                 num_layers=2, dropout=0.5):
        super(NCGCDModel, self).__init__()
        
        self.k_total = num_classes
        self.proj_dim = proj_channels
        
        self.convs = nn.ModuleList()
        self.gcn2_alpha = 0.1
        self.gcn2_theta = 0.5
        self.gcn2_shared_weights = True

        self.input_proj = nn.Linear(in_channels, hidden_channels)
        for i in range(num_layers):
            self.convs.append(
                GCN2Conv(
                    channels=hidden_channels,
                    alpha=self.gcn2_alpha,
                    theta=self.gcn2_theta,
                    layer=i + 1,
                    shared_weights=self.gcn2_shared_weights,
                    normalize=True,
                )
            )

        self.dropout = dropout
        
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True), 
            nn.Linear(hidden_channels, proj_channels)
        )
        
        self.register_buffer("prototypes", torch.zeros(num_classes, proj_channels))
        self.prototypes_initialized = False

    def init_prototypes(self, device):
        if not self.prototypes_initialized:
            d = self.proj_dim
            k = self.k_total
            protos = get_simplex_etf(k, d, device)
            self.prototypes.data.copy_(protos)
            self.prototypes_initialized = True

    def forward_encoder(self, x, edge_index):
        x = self.input_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x

    def forward(self, x, edge_index, edge_weight=None):
        h = self.forward_encoder(x, edge_index)
        
        z = self.proj_head(h)
        
        z = F.normalize(z, dim=1)
        
        return z, h

class NCGCDLoss(nn.Module):
    def __init__(self, beta, gamma, lambda_sup, tau, sample_size=4096):
        super(NCGCDLoss, self).__init__()
        self.beta = beta
        self.gamma = gamma
        self.lambda_sup = lambda_sup
        self.tau = tau
        self.sample_size = sample_size
        
        self.mse = nn.MSELoss()

    def contrastive_loss(self, z1, z2, mask_labeled, y_true):
        device = z1.device
        num_nodes = z1.size(0)

        if num_nodes > self.sample_size:
            idx_unsup = torch.randperm(num_nodes, device=device)[:self.sample_size]
        else:
            idx_unsup = torch.arange(num_nodes, device=device)

        a1 = z1[idx_unsup]
        a2 = z2[idx_unsup]
        B = a1.size(0)

        z = torch.cat([a1, a2], dim=0)  # [2B, D]
        logits = torch.mm(z, z.t()) / self.tau  # [2B, 2B]

        self_mask = torch.eye(2 * B, device=device, dtype=torch.bool)
        logits = logits.masked_fill(self_mask, -1e9)

        pos_idx = torch.arange(2 * B, device=device)
        pos_idx = (pos_idx + B) % (2 * B)  # 0->B, ..., B-1->2B-1, B->0, ...

        loss_unsup = F.cross_entropy(logits, pos_idx)

        loss_sup = torch.tensor(0.0, device=device)

        labeled_indices = mask_labeled.nonzero(as_tuple=False).view(-1)
        num_labeled = labeled_indices.numel()

        if num_labeled > 0:
            if num_labeled > self.sample_size:
                perm = torch.randperm(num_labeled, device=device)[:self.sample_size]
                idx_sup = labeled_indices[perm]
            else:
                idx_sup = labeled_indices

            s1 = z1[idx_sup]
            s2 = z2[idx_sup]
            y = y_true[idx_sup].long()
            Bs = s1.size(0)

            z_sup = torch.cat([s1, s2], dim=0)  # [2Bs, D]
            y_sup = torch.cat([y, y], dim=0)    # [2Bs]

            logits_sup = torch.mm(z_sup, z_sup.t()) / self.tau  # [2Bs, 2Bs]
            self_mask_sup = torch.eye(2 * Bs, device=device, dtype=torch.bool)
            logits_sup = logits_sup.masked_fill(self_mask_sup, -1e9)

            exp_logits = torch.exp(logits_sup)
            denom = exp_logits.sum(dim=1, keepdim=True) + 1e-8
            log_prob = logits_sup - torch.log(denom)

            pos_mask = (y_sup.unsqueeze(0) == y_sup.unsqueeze(1)) & (~self_mask_sup)
            pos_mask_f = pos_mask.float()

            num_pos = pos_mask_f.sum(dim=1)  # [2Bs]
            valid = num_pos > 0

            if valid.any():
                loss_i = -(pos_mask_f * log_prob).sum(dim=1) / (num_pos + 1e-8)
                loss_sup = loss_i[valid].mean()

        return (1 - self.lambda_sup) * loss_unsup + self.lambda_sup * loss_sup

    def compute_loss(self, z1, z2, 
                     p_targets_sup, p_targets_unsup, 
                     mask_labeled, high_conf_mask, 
                     etf_protos, y_true):
        
        loss_rep = self.contrastive_loss(z1, z2, mask_labeled, y_true)
        
        loss_etf_s = torch.tensor(0.0, device=z1.device)
        if mask_labeled.any():
            idx_s = p_targets_sup[mask_labeled]
            protos_s = etf_protos[idx_s]
            loss_etf_s = self.mse(z1[mask_labeled], protos_s)
            
        loss_etf_u = torch.tensor(0.0, device=z1.device)
        if high_conf_mask.any():
            idx_u = p_targets_unsup[high_conf_mask]
            protos_u = etf_protos[idx_u]
            loss_etf_u = self.mse(z1[high_conf_mask], protos_u)
            
        loss_etf = (1 - self.gamma) * loss_etf_u + self.gamma * loss_etf_s
        
        total_loss = loss_rep + self.beta * loss_etf
        
        return total_loss, loss_rep.item(), loss_etf.item()

def linear_assignment(cost_matrix):
    cost_matrix = cost_matrix.cpu().detach().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return row_ind, col_ind

def scm_match(y_pred, y_target, num_classes):
    device = y_pred.device
    conf_mat = torch.zeros((num_classes, num_classes), device=device, dtype=torch.long)
    conf_mat.index_put_((y_pred, y_target), torch.ones_like(y_pred, dtype=torch.long), accumulate=True)
    
    row_ind, col_ind = linear_assignment(-conf_mat)
    
    mapping = torch.zeros(num_classes, device=device, dtype=torch.long)
    mapping[row_ind] = torch.tensor(col_ind, device=device, dtype=torch.long)
    
    return mapping


def build_cluster_to_slot_mapping(cluster_ids_aligned: torch.Tensor,
                                  y_eval: torch.Tensor,
                                  mask_labeled: torch.Tensor,
                                  num_old: int,
                                  k_total: int) -> torch.Tensor:
    device = cluster_ids_aligned.device
    cluster_to_slot = torch.full((k_total,), -1, device=device, dtype=torch.long)

    if mask_labeled.any():
        preds_lab = cluster_ids_aligned[mask_labeled].long()  # cluster id in [0, k_total)
        y_lab = y_eval[mask_labeled].long()                   # eval old label in [0, num_old)

        conf = torch.zeros((num_old, k_total), device=device, dtype=torch.long)
        conf.index_put_((y_lab, preds_lab),
                        torch.ones_like(preds_lab, dtype=torch.long),
                        accumulate=True)

        row_ind, col_ind = linear_assignment(-conf)  # maximize counts
        for r, c in zip(row_ind, col_ind):
            if r < num_old:
                cluster_to_slot[c] = int(r)

    remaining_clusters = (cluster_to_slot < 0).nonzero(as_tuple=False).view(-1)
    novel_slots = torch.arange(num_old, k_total, device=device, dtype=torch.long)

    used_slots = torch.zeros((k_total,), device=device, dtype=torch.bool)
    used_slots[cluster_to_slot[cluster_to_slot >= 0]] = True
    free_slots = (~used_slots).nonzero(as_tuple=False).view(-1)

    remaining_clusters = remaining_clusters.sort().values
    for idx, c in enumerate(remaining_clusters):
        cluster_to_slot[c] = free_slots[idx]

    if (cluster_to_slot < 0).any():
        raise RuntimeError("cluster_to_slot contains unassigned entries; mapping construction failed.")
    if torch.unique(cluster_to_slot).numel() != k_total:
        raise RuntimeError("cluster_to_slot is not a permutation; duplicate slot assignment detected.")

    return cluster_to_slot

@torch.no_grad()
def evaluate_internal(model, data, eval_mask,
                      num_old, k_total,
                      old_map, new_map):
    model.eval()

    if eval_mask is None or (not eval_mask.any()):
        return {}

    z, _ = model(data.x, data.edge_index)
    sim = z @ model.prototypes.t()
    pred_idx_all = sim.argmax(dim=1)

    mask_old = eval_mask & (data.y_eval < num_old)
    mask_new = eval_mask & (data.y_eval >= num_old)

    y_true_global = torch.full_like(data.y, -1, dtype=torch.long)

    if mask_old.any():
        y_true_global[mask_old] = old_map[data.y[mask_old].long()]
    if mask_new.any():
        y_true_global[mask_new] = new_map[data.y[mask_new].long()] + num_old

    valid_mask = (y_true_global >= 0)
    if not valid_mask.any():
        res = {"all_acc": 0.0, "old_acc": 0.0, "novel_acc": 0.0}
    else:
        y_pred_valid = pred_idx_all[valid_mask]
        y_true_valid = y_true_global[valid_mask]

        conf_mat = torch.zeros((k_total, k_total), dtype=torch.long, device=sim.device)
        conf_mat.index_put_(
            (y_pred_valid, y_true_valid),
            torch.ones_like(y_pred_valid, dtype=torch.long),
            accumulate=True
        )

        C = conf_mat.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C.max() - C)

        map_tensor = torch.full((k_total,), -1, device=sim.device, dtype=torch.long)
        map_tensor[torch.tensor(row_ind, device=sim.device)] = torch.tensor(col_ind, device=sim.device)

        y_pred_aligned = map_tensor[y_pred_valid]
        correct_vec = (y_pred_aligned == y_true_valid)

        is_old_sample = y_true_valid < num_old
        is_new_sample = ~is_old_sample

        acc_all = float(correct_vec.float().mean().item())
        acc_old = float(correct_vec[is_old_sample].float().mean().item()) if is_old_sample.any() else 0.0
        acc_new = float(correct_vec[is_new_sample].float().mean().item()) if is_new_sample.any() else 0.0

        res = {"all_acc": acc_all, "old_acc": acc_old, "novel_acc": acc_new}

    return res


def train_gcd(args, data, train_loader, info):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    old_classes = info['old_classes']
    new_classes = info['new_classes']
    num_old = info['num_old']
    k_total = info['num_classes']
    raw_to_eval_map = torch.full((k_total,), -1, dtype=torch.long, device=device)
    for i, c in enumerate(old_classes):
        raw_to_eval_map[c] = i
    for i, c in enumerate(new_classes):
        raw_to_eval_map[c] = num_old + i

    data.y_eval = raw_to_eval_map[data.y.to(device)]

    old_map = torch.full((k_total,), -1, dtype=torch.long, device=device)
    new_map = torch.full((k_total,), -1, dtype=torch.long, device=device)
    for i, c in enumerate(old_classes):
        old_map[c] = i
    for i, c in enumerate(new_classes):
        new_map[c] = i
    
    model = NCGCDModel(
        in_channels=data.num_features,
        hidden_channels=args.hidden_dim,
        proj_channels=args.proj_dim,
        num_classes=k_total,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    model.init_prototypes(device)
    model.k_old = num_old  # for metric definitions / slot semantics
    
    loss_module = NCGCDLoss(
        beta=args.beta, 
        gamma=args.gamma, 
        lambda_sup=args.lambda_sup, 
        tau=args.tau,
        sample_size=args.n_sample
    ).to(device)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    
    cluster_ids_prev = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    slot_ids_prev = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    centers_aligned = None
    
    top3_all = []
    
    for epoch in range(1, args.epochs + 1):
        
        if (epoch - 1) % args.T == 0:
            model.eval()
            with torch.no_grad():
                z_clean, _ = model(data.x.to(device), data.edge_index.to(device))
                z_cpu = z_clean.cpu().numpy()

                kmeans = KMeans(n_clusters=k_total, n_init=10, random_state=args.seed + epoch)
                cluster_ids_raw_np = kmeans.fit_predict(z_cpu)

                centers_raw = torch.tensor(kmeans.cluster_centers_, device=device, dtype=torch.float32)
                centers_raw = F.normalize(centers_raw, dim=1)

                cluster_ids_raw = torch.tensor(cluster_ids_raw_np, dtype=torch.long, device=device)

                if epoch == 1:
                    cluster_ids_aligned = cluster_ids_raw
                    map_unsup = torch.arange(k_total, device=device)
                else:
                    map_unsup = scm_match(cluster_ids_raw, cluster_ids_prev, k_total)
                    cluster_ids_aligned = map_unsup[cluster_ids_raw]

                cluster_ids_prev = cluster_ids_aligned

                centers_cluster_aligned = torch.empty_like(centers_raw)
                centers_cluster_aligned[map_unsup] = centers_raw
                centers_cluster_aligned = F.normalize(centers_cluster_aligned, dim=1)

                mask_lab = data.mask_labeled.to(device)
                cluster_to_slot = build_cluster_to_slot_mapping(
                    cluster_ids_aligned=cluster_ids_aligned,
                    y_eval=data.y_eval.to(device),
                    mask_labeled=mask_lab,
                    num_old=num_old,
                    k_total=k_total
                )

                slot_ids_prev = cluster_to_slot[cluster_ids_aligned]

                centers_aligned = torch.empty_like(centers_cluster_aligned)
                centers_aligned[cluster_to_slot] = centers_cluster_aligned

        model.train()
        batch_data = next(iter(train_loader))
        views, _, _, _ = batch_data
        view1_x, view2_x = views[0].to(device), views[1].to(device)
        
        aug = train_loader.augmentor
        edge_index_1 = aug.drop_edge(data.edge_index).to(device)
        edge_index_2 = aug.drop_edge(data.edge_index).to(device)
        
        optimizer.zero_grad()
        
        z1, _ = model(view1_x, edge_index_1)
        z2, _ = model(view2_x, edge_index_2)
        
        pseudo_labels = slot_ids_prev
        target_centers = centers_aligned[pseudo_labels]
        sims = (z1 * target_centers).sum(dim=1)
        
        high_conf_mask = torch.zeros_like(sims, dtype=torch.bool)
        for k in range(k_total):
            mask_k = (pseudo_labels == k)
            if not mask_k.any():
                continue
            sim_k = sims[mask_k]
            k_size = sim_k.numel()
            n_top = max(1, int(k_size * args.alpha))
            _, top_idx_local = torch.topk(sim_k, n_top)
            global_indices = mask_k.nonzero(as_tuple=True)[0]
            high_conf_mask[global_indices[top_idx_local]] = True
            
        high_conf_mask = high_conf_mask & (~data.mask_labeled.to(device))
        
        loss, _, _ = loss_module.compute_loss(
            z1=z1, z2=z2,
            p_targets_sup=data.y_eval.to(device),
            p_targets_unsup=slot_ids_prev,
            mask_labeled=data.mask_labeled.to(device),
            high_conf_mask=high_conf_mask,
            etf_protos=model.prototypes,
            y_true=data.y_eval
        )
        
        loss.backward()
        optimizer.step()
        
        res_test = evaluate_internal(
            model, data.to(device), data.test_mask.to(device),
            num_old=num_old, k_total=k_total,
            old_map=old_map, new_map=new_map
        )

        update_topk(top3_all, {
            'epoch': float(epoch),
            'all_acc': float(res_test.get('all_acc', 0.0)),
            'old_acc': float(res_test.get('old_acc', 0.0)),
            'novel_acc': float(res_test.get('novel_acc', 0.0))
        }, key='all_acc')

        print(
            f"Ep {epoch:03d} | Test ACC old/novel/all: "
            f"{res_test.get('old_acc', 0.0):.4f}/{res_test.get('novel_acc', 0.0):.4f}/{res_test.get('all_acc', 0.0):.4f}"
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

def parse_args():
    parser = argparse.ArgumentParser(description="NC-GCD Graph Training")
    
    parser.add_argument('--dataset', type=str, default='Cora')
    parser.add_argument('--root', type=str, default='./data')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--proj_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--batch_size', type=int, default=0)
    
    parser.add_argument('--T', type=int, default=5, help="Clustering period")
    parser.add_argument('--beta', type=float, default=1.0, help="Weight for ETF loss")
    parser.add_argument('--gamma', type=float, default=0.5, help="Weight for Supervised ETF loss part")
    parser.add_argument('--alpha', type=float, default=0.5, help="High confidence ratio")
    parser.add_argument('--lambda_sup', type=float, default=0.5, help="Weight for SupCon loss")
    parser.add_argument('--tau', type=float, default=0.07, help="Temperature")
    parser.add_argument('--n_sample', type=int, default=4096, help="Sampling size for contrastive loss")
    
    parser.add_argument('--aug_pe', type=float, default=0.2)
    parser.add_argument('--aug_pf', type=float, default=0.2)
    
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_freq', type=int, default=5)
    parser.add_argument('--config', type=str, default='configs.json')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_data = json.load(f)
        if args.dataset in config_data:
            print(f"[*] Loading config for {args.dataset}")
            for k, v in config_data[args.dataset].items():
                setattr(args, k, v)
    
    set_seed(args.seed)
    
    train_loader, data, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
        sampling_seed=args.seed
    )
    
    print(f"Dataset Info: {info}")
    
    train_gcd(args, data, train_loader, info)

if __name__ == "__main__":
    main()
