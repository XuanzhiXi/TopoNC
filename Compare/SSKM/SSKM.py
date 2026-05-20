import argparse
import numpy as np
import torch
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Tuple, Optional

from data_loader import get_gcd_data

class ConstrainedSSKMeans:
    def __init__(self, n_clusters: int, n_old_classes: int, max_iter: int = 200, n_init: int = 10, tol: float = 1e-6, random_state: int = None):
        self.n_clusters = n_clusters
        self.n_old_classes = n_old_classes
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
        self.random_state = random_state
        
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = np.inf

    def fit(self, X: np.ndarray, y: np.ndarray, mask_labeled: np.ndarray, old_classes: List[int]):
        X = X.astype(np.float32)
        n_samples, n_features = X.shape
        n_novel = self.n_clusters - self.n_old_classes
        
        old_class_to_cluster = {c: i for i, c in enumerate(old_classes)}
        
        best_inertia = np.inf
        best_centers = None
        best_labels = None
        
        rng = np.random.RandomState(self.random_state)
        
        for init_idx in range(self.n_init):
            centroids = np.zeros((self.n_clusters, n_features), dtype=np.float32)
            
            for c_true, c_cluster in old_class_to_cluster.items():
                idx = np.where(mask_labeled & (y == c_true))[0]
                if len(idx) > 0:
                    centroids[c_cluster] = X[idx].mean(axis=0)
                else:
                    centroids[c_cluster] = X.mean(axis=0)
            
            if n_novel > 0:
                X_unlabeled = X[~mask_labeled]
                km_pp = KMeans(n_clusters=n_novel, init='k-means++', n_init=1, max_iter=1, random_state=rng)
                km_pp.fit(X_unlabeled)
                centroids[self.n_old_classes:] = km_pp.cluster_centers_
            
            for iter_idx in range(self.max_iter):
                prev_centroids = centroids.copy()
                
                x2 = np.sum(X**2, axis=1, keepdims=True)
                c2 = np.sum(centroids**2, axis=1, keepdims=True).T
                dist = x2 + c2 - 2 * np.dot(X, centroids.T)
                
                assign = np.argmin(dist, axis=1)
                
                for c_true, c_cluster in old_class_to_cluster.items():
                    idx = np.where(mask_labeled & (y == c_true))[0]
                    assign[idx] = c_cluster
                
                for k in range(self.n_clusters):
                    members = X[assign == k]
                    if len(members) > 0:
                        centroids[k] = members.mean(axis=0)
                
                shift = np.sum((centroids - prev_centroids)**2)
                if shift < self.tol:
                    break
            
            c2_final = np.sum(centroids**2, axis=1, keepdims=True).T
            dist_final = x2 + c2_final - 2 * np.dot(X, centroids.T)
            min_dist = dist_final[np.arange(n_samples), assign]
            inertia = np.sum(min_dist)
            
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centroids.copy()
                best_labels = assign.copy()

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self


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
def evaluate_metrics(
    pred_idx_np: np.ndarray, 
    y_tensor: torch.Tensor, 
    mask: torch.Tensor, 
    old_classes: List[int], 
    num_classes: int
) -> Dict[str, float]:
    device = y_tensor.device
    pred_idx_all = torch.from_numpy(pred_idx_np).to(device=device, dtype=torch.long)
    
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
        
        C = conf_mat.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C.max() - C)
        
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
        results['all_acc'] = 0.0
        results['old_acc'] = 0.0
        results['new_acc'] = 0.0

    return results

def main():
    parser = argparse.ArgumentParser(description="Constrained SS-KM Baseline for GCD")
    parser.add_argument("--dataset", type=str, default="Cora", help="Dataset name")
    parser.add_argument("--root", type=str, default="./data", help="Path to data")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID for evaluation (algorithm runs on CPU usually)")
    parser.add_argument("--prop_train_labels", type=float, default=0.5, help="Ratio of labeled data")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    _, data, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=0.0, 
        aug_pf=0.0
    )
    
    data = data.to(device)
    
    if torch.is_tensor(data.x):
        feats = data.x.detach().cpu().numpy()
    else:
        feats = data.x
        
    y_true = data.y.detach().cpu().numpy()
    mask_labeled = data.mask_labeled.detach().cpu().numpy().astype(bool)
    
    num_classes = info['num_classes']
    old_classes = info['old_classes']
    num_old = info['num_old']
    
    sskm = ConstrainedSSKMeans(
        n_clusters=num_classes, 
        n_old_classes=num_old, 
        max_iter=200, 
        n_init=10, 
        tol=1e-6,
        random_state=args.seed
    )
    
    sskm.fit(feats, y_true, mask_labeled, old_classes)
    
    test_res = evaluate_metrics(
        sskm.labels_,
        data.y,
        data.test_mask,
        old_classes,
        num_classes
    )

    print("\n\n=== Final Test Metrics ===")
    print(
        f"ACC(old/novel/all): {test_res['old_acc']*100:.2f}/{test_res['new_acc']*100:.2f}/{test_res['all_acc']*100:.2f}"
    )

if __name__ == "__main__":
    main()
