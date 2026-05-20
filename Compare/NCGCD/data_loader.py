import torch
from torch_geometric.datasets import Amazon, AttributedGraphDataset, Coauthor, Planetoid
from torch_geometric.utils import dropout_edge


class GraphAugmentor:
    """Graph augmentations for full-graph training."""

    def __init__(self, pe: float = 0.2, pf: float = 0.2):
        self.pe = float(pe)
        self.pf = float(pf)

    def mask_feature(self, x: torch.Tensor) -> torch.Tensor:
        """Apply element-wise feature masking."""
        if self.pf <= 0.0:
            return x
        mask = torch.empty_like(x).bernoulli_(1.0 - self.pf)
        return x * mask

    def drop_edge(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Randomly drop undirected edges."""
        if self.pe <= 0.0:
            return edge_index
        edge_index_aug, _ = dropout_edge(edge_index, p=self.pe, force_undirected=True)
        return edge_index_aug


class GraphGCDDataLoader:
    """Full-graph loader that yields one batch per epoch."""

    def __init__(self, data, augmentor: GraphAugmentor | None = None):
        self.data = data
        self.augmentor = augmentor if augmentor is not None else GraphAugmentor(pe=0.0, pf=0.0)

    def __iter__(self):
        device = self.data.x.device
        uq_idxs = torch.arange(self.data.num_nodes, device=device, dtype=torch.long)

        labels = self.data.y
        mask_lab = self.data.mask_labeled.to(device=device)

        x = self.data.x
        views = [
            self.augmentor.mask_feature(x.clone()),
            self.augmentor.mask_feature(x.clone()),
        ]

        yield views, labels, uq_idxs, mask_lab

    def __len__(self):
        return 1


def _make_generator(seed: int) -> torch.Generator:
    """Create a seeded CPU generator."""
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def generate_random_masks(
    data,
    train_ratio: float = 0.2,
    test_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """Generate stratified train/val/test masks."""
    del val_ratio

    num_nodes = data.num_nodes
    y = data.y
    num_classes = int(y.max().item()) + 1
    g = _make_generator(seed)

    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)

    for c in range(num_classes):
        idx_c = torch.where(y == c)[0]
        num_c = idx_c.numel()
        idx_c = idx_c[torch.randperm(num_c, generator=g)]

        n_train = int(train_ratio * num_c)
        n_test = int(test_ratio * num_c)
        # Val uses the remainder after train/test rounding.
        train_idx = idx_c[:n_train]
        test_idx = idx_c[n_train : n_train + n_test]
        val_idx = idx_c[n_train + n_test :]

        data.train_mask[train_idx] = True
        data.test_mask[test_idx] = True
        data.val_mask[val_idx] = True

    n_train_total = int(data.train_mask.sum())
    n_test_total = int(data.test_mask.sum())
    n_val_total = int(data.val_mask.sum())

    print(f"  [Split Info] Generated stratified split (seed={seed}):")
    print(f"    Train: {n_train_total} ({n_train_total / num_nodes:.1%})")
    print(f"    Test:  {n_test_total} ({n_test_total / num_nodes:.1%})")
    print(f"    Val:   {n_val_total} ({n_val_total / num_nodes:.1%})")

    return data


def split_old_new_classes(num_classes: int, num_old: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Split classes into old and new subsets."""
    if not (0 < num_old < num_classes):
        raise ValueError(f"num_old must be in (0, {num_classes}), got {num_old}")

    g = _make_generator(seed)
    perm = torch.randperm(num_classes, generator=g).tolist()
    old_classes = perm[:num_old]
    new_classes = perm[num_old:]
    return old_classes, new_classes


def stratified_subsample_indices(
    y: torch.Tensor,
    candidate_mask: torch.Tensor,
    classes: list[int],
    prop: float = 0.5,
    seed: int = 0,
) -> torch.Tensor:
    """Sample labeled nodes from a candidate mask class by class."""
    g = _make_generator(seed)
    labeled_indices: list[torch.Tensor] = []

    for c in classes:
        idx_c = torch.where(candidate_mask & (y == c))[0]
        if idx_c.numel() == 0:
            continue

        idx_c = idx_c[torch.randperm(idx_c.numel(), generator=g)]
        n = int(idx_c.numel() * prop)
        if n == 0 and idx_c.numel() > 0:
            n = 1

        labeled_indices.append(idx_c[:n])

    if not labeled_indices:
        return torch.tensor([], dtype=torch.long)

    return torch.cat(labeled_indices, dim=0)


def build_gcd_masks(data, old_classes: list[int]) -> dict:
    """Build old/new masks on top of train/val/test masks."""
    num_classes = int(data.y.max().item()) + 1

    old_lookup = torch.zeros(num_classes, dtype=torch.bool, device=data.y.device)
    old_lookup[torch.tensor(old_classes, dtype=torch.long, device=data.y.device)] = True
    is_old_node = old_lookup[data.y]
    is_new_node = ~is_old_node

    data.is_old_node = is_old_node
    data.is_new_node = is_new_node

    data.mask_train_old = data.train_mask & is_old_node
    data.mask_train_new = data.train_mask & is_new_node
    data.mask_val_old = data.val_mask & is_old_node
    data.mask_val_new = data.val_mask & is_new_node
    data.mask_test_old = data.test_mask & is_old_node
    data.mask_test_new = data.test_mask & is_new_node

    return {
        "num_classes": num_classes,
        "num_old": len(old_classes),
    }


def get_gcd_data(
    dataset_name: str,
    root: str = "./data",
    prop_train_labels: float = 0.5,
    aug_pe: float = 0.2,
    aug_pf: float = 0.2,
    class_split_seed: int = 0,
    sampling_seed: int = 0,
):
    """Load a supported dataset and prepare Graph GCD masks."""
    print(f"Loading {dataset_name} for Graph GCD (full-graph mode)...")

    if dataset_name in ["Cora", "Citeseer", "Pubmed"]:
        dataset = Planetoid(root=root, name=dataset_name, split="public")
        data = dataset[0]
        print(f"  [Info] Using Planetoid public split for {dataset_name}")

    elif dataset_name in ["Computers", "Photo"]:
        dataset = Amazon(root=root, name=dataset_name)
        data = dataset[0]
        data = generate_random_masks(data, seed=sampling_seed)

    elif dataset_name == "Wiki":
        dataset = AttributedGraphDataset(root=root, name="Wiki")
        data = dataset[0]
        data = generate_random_masks(data, seed=sampling_seed)

    elif dataset_name in ["CS", "Physics"]:
        dataset = Coauthor(root=root, name=dataset_name)
        data = dataset[0]
        data = generate_random_masks(data, seed=sampling_seed)

    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    num_classes = int(dataset.num_classes)
    num_old = num_classes // 2
    old_classes, new_classes = split_old_new_classes(
        num_classes,
        num_old=num_old,
        seed=class_split_seed,
    )
    print(f"  [Info] Using random old/new class split (seed={class_split_seed})")

    build_gcd_masks(data, old_classes=old_classes)

    # Labeled nodes are sampled only from train & old.
    labeled_indices = stratified_subsample_indices(
        y=data.y,
        candidate_mask=data.mask_train_old,
        classes=old_classes,
        prop=prop_train_labels,
        seed=sampling_seed,
    )

    data.mask_labeled = torch.zeros(data.num_nodes, dtype=torch.bool)
    if labeled_indices.numel() > 0:
        data.mask_labeled[labeled_indices] = True

    data.mask_unlabeled_train = data.train_mask & (~data.mask_labeled)
    data.mask_unlabeled_all = ~data.mask_labeled

    augmentor = GraphAugmentor(pe=aug_pe, pf=aug_pf)
    train_loader = GraphGCDDataLoader(data, augmentor)

    info = {
        "dataset": dataset_name,
        "num_nodes": int(data.num_nodes),
        "num_classes": num_classes,
        "num_old": num_old,
        "old_classes": old_classes,
        "new_classes": new_classes,
        "prop_train_labels": float(prop_train_labels),
        "n_labeled": int(labeled_indices.numel()),
        "n_train_old": int(data.mask_train_old.sum().item()),
        "n_train_new": int(data.mask_train_new.sum().item()),
        "n_val_old": int(data.mask_val_old.sum().item()),
        "n_val_new": int(data.mask_val_new.sum().item()),
        "n_test_old": int(data.mask_test_old.sum().item()),
        "n_test_new": int(data.mask_test_new.sum().item()),
    }

    print(f"  Old Classes: {old_classes}")
    print(f"  New Classes: {new_classes}")
    print(f"  Labeled Train Nodes: {info['n_labeled']} / Train-Old Nodes: {info['n_train_old']}")
    print(f"  Val Nodes (Old/New): {info['n_val_old']} / {info['n_val_new']}")
    print(f"  Test Nodes (Old/New): {info['n_test_old']} / {info['n_test_new']}")

    return train_loader, data, info
