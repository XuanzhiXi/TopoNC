"""Load a saved TopoNC checkpoint and evaluate it without training."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import torch


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "configs.json")
LOG_PATH = os.path.join(SCRIPT_DIR, "eval.log")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_loader import get_gcd_data
from model import Model
from utils import (
    build_new_class_map,
    build_old_class_map,
    enable_console_and_file_logging,
    evaluate_gcd_accuracy,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a saved TopoNC checkpoint")

    # These options reconstruct the same data split and model shape used in training.
    p.add_argument("--dataset", type=str, default="Cora", choices=["Cora", "Computers", "Photo", "Wiki", "CS", "Physics"])
    p.add_argument("--root", type=str, required=True, help="Dataset root passed directly to the data loader.")
    p.add_argument("--prop_train_labels", type=float, default=0.5)
    p.add_argument("--aug_pe", type=float, default=0.2)
    p.add_argument("--aug_pf", type=float, default=0.2)
    p.add_argument("--class_split_seed", type=int, default=0)
    p.add_argument("--sampling_seed", type=int, default=0)

    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--feat_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--k_total", type=int, default=0, help="Use the dataset class count when set to 0.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tau_cls", type=float, default=0.2)

    p.add_argument("--ignore_checkpoint_args", action="store_true", help="Use CLI/config values instead of args saved in the checkpoint.")
    return p.parse_args()


def explicit_cli_options(argv: list[str]) -> set[str]:
    """Return argparse option names that were explicitly provided."""
    options: set[str] = set()
    for item in argv[1:]:
        if not item.startswith("--"):
            continue
        name = item[2:].split("=", 1)[0].replace("-", "_")
        options.add(name)
    return options


def find_checkpoint(dataset: str) -> str:
    """Find the single checkpoint for a dataset in ./checkpoints."""
    prefix = f"{dataset}_"
    matches = sorted(
        os.path.join(CHECKPOINT_DIR, name)
        for name in os.listdir(CHECKPOINT_DIR)
        if name.startswith(prefix) and name.endswith(".pt")
    )
    if not matches:
        raise FileNotFoundError(f"No checkpoint found for dataset '{dataset}' in {CHECKPOINT_DIR}.")
    if len(matches) > 1:
        names = ", ".join(os.path.basename(path) for path in matches)
        raise RuntimeError(f"Multiple checkpoints found for dataset '{dataset}': {names}")
    return matches[0]


def load_checkpoint(path: str, device: torch.device) -> dict[str, Any]:
    """Load a local checkpoint payload across PyTorch versions."""
    try:
        # Newer PyTorch versions expose weights_only; older versions do not.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")
    return checkpoint


def apply_config(args: argparse.Namespace, explicit_options: set[str]) -> None:
    """Fill missing CLI values from the dataset config."""
    if not os.path.exists(CONFIG_PATH):
        print(f"[Config] No config found at {CONFIG_PATH}; using current arguments.")
        return

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    if args.dataset not in config_data:
        print(f"[Config] No specific config found for {args.dataset} in {CONFIG_PATH}; using current arguments.")
        return

    print(f"[*] Loading specific configs for dataset: {args.dataset}")
    for key, value in config_data[args.dataset].items():
        if hasattr(args, key) and key not in explicit_options:
            setattr(args, key, value)


def apply_checkpoint_args(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    explicit_options: set[str],
) -> None:
    """Restore saved training arguments unless the user explicitly overrides them."""
    saved_args = checkpoint.get("args")
    if args.ignore_checkpoint_args or not isinstance(saved_args, dict):
        apply_config(args, explicit_options)
        return

    print("[*] Loading arguments saved in the checkpoint.")
    # Dataset selection and data root are evaluation-time inputs in this script.
    protected = {"dataset", "root", "ignore_checkpoint_args"}
    for key, value in saved_args.items():
        if hasattr(args, key) and key not in explicit_options and key not in protected:
            setattr(args, key, value)


def build_model(args: argparse.Namespace, data, info: dict[str, Any], device: torch.device) -> Model:
    """Rebuild the model architecture before loading saved weights."""
    num_classes = int(info["num_classes"])
    k_old = int(info["num_old"])
    k_total = int(args.k_total) if args.k_total and args.k_total > 0 else num_classes

    return Model(
        in_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        feat_dim=args.feat_dim,
        k_old=k_old,
        k_total=k_total,
        dropout=args.dropout,
        device=device,
    ).to(device)


def extract_model_state(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Support both full training payloads and raw state_dict checkpoints."""
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def evaluate_model(
    model: Model,
    data,
    info: dict[str, Any],
    device: torch.device,
    tau_cls: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate the loaded model on validation and test old/new splits."""
    num_classes = int(info["num_classes"])
    old_classes = info["old_classes"]
    new_classes = info["new_classes"]
    old_map = build_old_class_map(num_classes, old_classes, device)
    new_map = build_new_class_map(num_classes, new_classes, device)

    val_metrics = evaluate_gcd_accuracy(
        model, data, data.mask_val_old, data.mask_val_new,
        old_classes, new_classes, old_map, new_map, tau_cls
    )
    test_metrics = evaluate_gcd_accuracy(
        model, data, data.mask_test_old, data.mask_test_new,
        old_classes, new_classes, old_map, new_map, tau_cls
    )
    return val_metrics, test_metrics


def main() -> None:
    args = parse_args()
    explicit_options = explicit_cli_options(sys.argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # The dataset name selects one checkpoint from the local checkpoints folder.
    checkpoint_path = find_checkpoint(args.dataset)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = load_checkpoint(checkpoint_path, device)
    apply_checkpoint_args(args, checkpoint, explicit_options)
    set_seed(args.seed)

    enable_console_and_file_logging(LOG_PATH)
    print(f"=== Evaluate Checkpoint: {checkpoint_path} ===")

    # Recreate the original graph data, masks, and old/new class split.
    _, data_cpu, info = get_gcd_data(
        dataset_name=args.dataset,
        root=args.root,
        prop_train_labels=args.prop_train_labels,
        aug_pe=args.aug_pe,
        aug_pf=args.aug_pf,
        class_split_seed=args.class_split_seed,
        sampling_seed=args.sampling_seed,
    )
    data = data_cpu.to(device)

    # No optimizer, scheduler, Sinkhorn, or training loop is constructed here.
    model = build_model(args, data, info, device)
    model.load_state_dict(extract_model_state(checkpoint))

    saved_epoch = checkpoint.get("epoch")
    val_metrics, test_metrics = evaluate_model(model, data, info, device, args.tau_cls)

    epoch_text = f" Epoch {int(saved_epoch):03d}" if saved_epoch is not None else ""
    print(
        f"[Loaded{epoch_text}] "
        f"Val: Old={val_metrics['old_acc']:.4f} New={val_metrics['novel_acc']:.4f} All={val_metrics['all_acc']:.4f} "
        f"| Test: Old={test_metrics['old_acc']:.4f} New={test_metrics['novel_acc']:.4f} All={test_metrics['all_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
