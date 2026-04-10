from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data import (
    RetinoDataset,
    build_transforms,
    build_weighted_sampler,
    compute_class_weights,
    scan_dataset,
)
from src.losses import FocalLoss
from src.train_utils import EarlyStopping, evaluate, save_json, set_seed, train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="K-fold training for DR classifier")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_criterion(cfg: dict, class_weights: torch.Tensor | None, device: torch.device):
    loss_type = cfg["loss"]["type"].lower()
    weight = class_weights.to(device) if class_weights is not None else None

    if loss_type == "focal":
        gamma = float(cfg["loss"].get("focal_gamma", 2.0))
        return FocalLoss(gamma=gamma, weight=weight)

    label_smoothing = float(cfg["training"].get("label_smoothing", 0.0))
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("patient_id")["label"]
        .agg(lambda x: int(x.mode().iloc[0]))
        .reset_index()
        .rename(columns={"label": "patient_label"})
    )


def fold_loaders(df_train: pd.DataFrame, df_val: pd.DataFrame, cfg: dict, device: torch.device):
    image_size = int(cfg["dataset"]["image_size"])
    train_tfms = build_transforms(image_size=image_size, is_train=True, aug_cfg=cfg.get("augment", {}))
    eval_tfms = build_transforms(image_size=image_size, is_train=False, aug_cfg=cfg.get("augment", {}))

    train_ds = RetinoDataset(df_train, transform=train_tfms)
    val_ds = RetinoDataset(df_val, transform=eval_tfms)

    use_weighted_sampler = bool(cfg["sampling"].get("use_weighted_sampler", True))
    sampler = build_weighted_sampler(df_train["label"]) if use_weighted_sampler else None

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["dataset"].get("num_workers", 4))

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def run_fold(fold_idx: int, train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: dict, out_dir: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(
        cfg["model"]["name"],
        pretrained=bool(cfg["model"].get("pretrained", True)),
        num_classes=int(cfg["model"]["num_classes"]),
        drop_rate=float(cfg["model"].get("drop_rate", 0.0)),
    ).to(device)

    class_weights = None
    if bool(cfg["loss"].get("class_weighted", True)):
        class_weights = compute_class_weights(train_df["label"], int(cfg["model"]["num_classes"]))

    criterion = build_criterion(cfg, class_weights, device)

    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    scheduler = None
    if cfg["scheduler"]["type"].lower() == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(cfg["scheduler"].get("factor", 0.5)),
            patience=int(cfg["scheduler"].get("patience", 3)),
            min_lr=float(cfg["scheduler"].get("min_lr", 1e-6)),
        )

    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    early = EarlyStopping(
        patience=int(cfg["early_stopping"]["patience"]),
        min_delta=float(cfg["early_stopping"]["min_delta"]),
        mode=str(cfg["early_stopping"].get("mode", "max")),
    )

    train_loader, val_loader = fold_loaders(train_df, val_df, cfg, device)

    best_state = None
    best_metric = -float("inf")
    history = []

    max_epochs = int(cfg["training"]["max_epochs"])
    fold_dir = out_dir / f"fold_{fold_idx}"
    (fold_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    print(f"Fold {fold_idx}: train={len(train_df)}, val={len(val_df)}, device={device}")

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            use_amp,
            grad_clip_norm=float(cfg["training"].get("grad_clip_norm", 1.0)),
        )
        val_metrics = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step(val_metrics["macro_f1"])

        epoch_log = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_log)

        if val_metrics["macro_f1"] > best_metric:
            best_metric = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": best_state,
                    "optimizer_state": optimizer.state_dict(),
                    "best_macro_f1": best_metric,
                    "config": cfg,
                    "fold": fold_idx,
                },
                fold_dir / "checkpoints" / "best.pt",
            )

        if early.step(val_metrics["macro_f1"]):
            print(f"Fold {fold_idx}: early stopping at epoch {epoch}")
            break

    save_json(history, fold_dir / "history.json")

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate(model, val_loader, criterion, device)
    save_json(final_val, fold_dir / "val_report.json")
    return final_val


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["split"]["seed"]))

    root_df = scan_dataset(cfg["dataset"]["root"])
    patients = patient_table(root_df)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=int(cfg["split"]["seed"]))

    out_dir = Path(cfg["output"]["dir"]) / "kfold"
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_reports = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(patients["patient_id"], patients["patient_label"]), start=1
    ):
        train_ids = set(patients.iloc[train_idx]["patient_id"].tolist())
        val_ids = set(patients.iloc[val_idx]["patient_id"].tolist())

        fold_train = root_df[root_df["patient_id"].isin(train_ids)].reset_index(drop=True)
        fold_val = root_df[root_df["patient_id"].isin(val_ids)].reset_index(drop=True)

        fold_report = run_fold(fold_idx, fold_train, fold_val, cfg, out_dir)
        fold_report["fold"] = fold_idx
        fold_reports.append(fold_report)

    macro_f1_values = [r["macro_f1"] for r in fold_reports]
    macro_recall_values = [r["macro_recall"] for r in fold_reports]

    summary = {
        "folds": args.folds,
        "macro_f1_mean": float(np.mean(macro_f1_values)),
        "macro_f1_std": float(np.std(macro_f1_values)),
        "macro_recall_mean": float(np.mean(macro_recall_values)),
        "macro_recall_std": float(np.std(macro_recall_values)),
        "fold_reports": fold_reports,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("K-fold training complete.")
    print(f"Macro F1 mean/std: {summary['macro_f1_mean']:.4f} / {summary['macro_f1_std']:.4f}")
    print(f"Macro Recall mean/std: {summary['macro_recall_mean']:.4f} / {summary['macro_recall_std']:.4f}")


if __name__ == "__main__":
    main()
