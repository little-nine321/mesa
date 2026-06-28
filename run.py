"""
Run imbalanced graph domain adaptation experiments.

Usage
-----
# Run all 6 domain pairs with default config:
    python run.py

# Run a single pair:
    python run.py --source ACMv9_rs --target DBLPv7_ut

# Use a custom config:
    python run.py --config configs/default.json --source ACMv9_rs --target DBLPv7_ut

# Specify data directory and device:
    python run.py --data-dir ./datasets --device cuda:1
"""

import argparse
import json
import os.path as osp
import random

import numpy as np
import torch

from data import CitationImbalancedDataset
from model import ImbalancedDA


ALL_PAIRS = [
    ("ACMv9_rs", "Citationv1_ut"),
    ("ACMv9_rs", "DBLPv7_ut"),
    ("Citationv1_rs", "ACMv9_ut"),
    ("Citationv1_rs", "DBLPv7_ut"),
    ("DBLPv7_rs", "ACMv9_ut"),
    ("DBLPv7_rs", "Citationv1_ut"),
]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_single(source_name, target_name, config, data_dir, device):
    seed_everything(config.get("seed", 42))

    source_path = osp.join(data_dir, source_name)
    target_path = osp.join(data_dir, target_name)
    source_data = CitationImbalancedDataset(source_path, source_name)[0].to(device)
    target_data = CitationImbalancedDataset(target_path, target_name)[0].to(device)

    num_features = source_data.x.size(1)
    num_classes = len(np.unique(source_data.y.cpu().numpy()))

    model = ImbalancedDA(
        in_dim=num_features,
        hid_dim=config["nhid"],
        num_classes=num_classes,
        dropout=config["dropout_ratio"],
        encoder_type=config["encoder_type"],
        num_layers=config["num_layers"],
        weight_decay=config["weight_decay"],
        lr=config["lr"],
        epochs=config["epochs"],
        device=device,
        pseudo_threshold=config["pseudo_threshold"],
        source_end=config["source_end"],
        source_kl_start=config["source_kl_start"],
        target_kl_start=config["target_kl_start"],
        source_kl_weight=config["source_kl_weight"],
        target_kl_weight=config["target_kl_weight"],
        dropout_edge_rate=config["dropout_edge_rate"],
        mask_feat_rate=config["mask_feat_rate"],
        lw_type=config["lw_type"],
        lw_start=config["lw_start"],
        lw_freq=config["lw_freq"],
        ma=config["lw_ma"],
        lw_lambda=config["lw_lambda"],
        wmmd=config["wmmd"],
        wmmd_start=config["wmmd_start"],
        wmmd_weight=config["wmmd_weight"],
        mmd_classwise=config["mmd_classwise"],
        mmd_classwise_start=config["mmd_classwise_start"],
        mmd_classwise_weight=config["mmd_classwise_weight"],
        moe_lambda=config["moe_lambda"],
        gate_start=config["gate_start"],
        gate_lr=config["gate_lr"],
        gate_entropy_weight=config["gate_entropy_weight"],
        gate_marginal_weight=config["gate_marginal_weight"],
        gate_mask_start=config["gate_mask_start"],
        gate_logits_init=config["gate_logits_init"],
    )

    results = model.fit(source_data, target_data)
    return results


def main():
    parser = argparse.ArgumentParser(description="Imbalanced Graph Domain Adaptation")
    parser.add_argument("--config", type=str, default="configs/default.json",
                        help="Path to JSON config file")
    parser.add_argument("--data-dir", type=str, default="./datasets",
                        help="Root directory containing dataset folders")
    parser.add_argument("--source", type=str, default=None,
                        help="Source domain name (e.g., ACMv9_rs). If omitted, run all pairs.")
    parser.add_argument("--target", type=str, default=None,
                        help="Target domain name (e.g., DBLPv7_ut). If omitted, run all pairs.")
    parser.add_argument("--device", type=str, default=None,
                        help="Device override (e.g., cuda:0, cpu)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed override")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = json.load(f)

    if args.seed is not None:
        config["seed"] = args.seed

    device = args.device or config.get("device", "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"

    if args.source and args.target:
        pairs = [(args.source, args.target)]
    else:
        pairs = ALL_PAIRS

    all_results = {}
    for source, target in pairs:
        task = f"{source} -> {target}"
        print(f"\n{'='*60}")
        print(f"  Task: {task}")
        print(f"{'='*60}")

        results = run_single(source, target, config, args.data_dir, device)
        all_results[task] = results

        print(f"\n  Best Micro-F1: {results['best_micro_f1']:.4f} (epoch {results['best_micro_epoch']})")
        print(f"  Best Macro-F1: {results['best_macro_f1']:.4f} (epoch {results['best_macro_epoch']})")
        print(f"  Best AUC-ROC:  {results['best_auc_roc']:.4f} (epoch {results['best_auc_epoch']})")
        print(f"  Last Micro-F1: {results['last_micro_f1']:.4f}")
        print(f"  Last Macro-F1: {results['last_macro_f1']:.4f}")
        print(f"  Last AUC-ROC:  {results['last_auc_roc']:.4f}")

    if len(pairs) > 1:
        print(f"\n{'='*60}")
        print("  Summary")
        print(f"{'='*60}")
        print(f"  {'Task':<35} {'Micro-F1':>8} {'Macro-F1':>8} {'AUC-ROC':>8}")
        print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8}")
        for task, r in all_results.items():
            print(f"  {task:<35} {r['best_micro_f1']:>8.4f} {r['best_macro_f1']:>8.4f} {r['best_auc_roc']:>8.4f}")


if __name__ == "__main__":
    main()
