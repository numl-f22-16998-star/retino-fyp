from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data import (
    RetinoDataset,
    build_transforms,
    build_weighted_sampler,
    compute_class_weights,
    make_patient_level_split,
    save_splits,
    scan_dataset,
)
from src.losses import FocalLoss
from src.train_utils import EarlyStopping, evaluate, save_json, set_seed, train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train DR classifier")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    parser.add_argument("--auto-resume", action="store_true", help="Auto-resume from output_dir/checkpoints/last.pt")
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


def ensure_splits(cfg: dict):
    split_dir = Path(cfg["dataset"]["split_dir"])
    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    test_csv = split_dir / "test.csv"

    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        return

    df = scan_dataset(cfg["dataset"]["root"])
    splits = make_patient_level_split(
        df,
        val_size=float(cfg["split"]["val_size"]),
        test_size=float(cfg["split"]["test_size"]),
        seed=int(cfg["split"]["seed"]),
    )
    save_splits(splits, split_dir)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    set_seed(int(cfg["split"]["seed"]))
    ensure_splits(cfg)

    output_dir = Path(cfg["output"]["dir"])
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    split_dir = Path(cfg["dataset"]["split_dir"])
    train_df = pd.read_csv(split_dir / "train.csv")
    val_df = pd.read_csv(split_dir / "val.csv")
    test_df = pd.read_csv(split_dir / "test.csv")

    image_size = int(cfg["dataset"]["image_size"])
    train_tfms = build_transforms(image_size=image_size, is_train=True, aug_cfg=cfg.get("augment", {}))
    eval_tfms = build_transforms(image_size=image_size, is_train=False, aug_cfg=cfg.get("augment", {}))

    train_ds = RetinoDataset(train_df, transform=train_tfms)
    val_ds = RetinoDataset(val_df, transform=eval_tfms)
    test_ds = RetinoDataset(test_df, transform=eval_tfms)

    use_weighted_sampler = bool(cfg["sampling"].get("use_weighted_sampler", True))
    sampler = build_weighted_sampler(train_df["label"]) if use_weighted_sampler else None

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["dataset"].get("num_workers", 4))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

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

    history = []
    best_state = None
    best_metric = -float("inf")
    max_epochs = int(cfg["training"]["max_epochs"])
    start_epoch = 1

    # Resume path priority: explicit --resume, then --auto-resume from last.pt
    resume_path = Path(args.resume) if args.resume else None
    if resume_path is None and args.auto_resume:
        candidate = ckpt_dir / "last.pt"
        if candidate.exists():
            resume_path = candidate

    if resume_path is not None and resume_path.exists():
        print(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])

        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if "scaler_state" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state"])

        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        history = checkpoint.get("history", [])
        best_metric = float(checkpoint.get("best_macro_f1", best_metric))
        early.best = best_metric
        early.counter = 0
        best_state = copy.deepcopy(model.state_dict())
        print(f"Resume start epoch: {start_epoch}")
        print(f"Best val macro F1 so far: {best_metric:.4f}")

    print(f"Training on device: {device}")
    print(f"Max epochs: {max_epochs}")

    for epoch in range(start_epoch, max_epochs + 1):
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

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_macro_recall={val_metrics['macro_recall']:.4f}"
        )

        if val_metrics["macro_f1"] > best_metric:
            best_metric = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": best_state,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state": scaler.state_dict(),
                    "best_macro_f1": best_metric,
                    "history": history,
                    "config": cfg,
                },
                ckpt_dir / "best.pt",
            )

        # Always save last checkpoint so interrupted Colab runs can resume.
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state": scaler.state_dict(),
                "best_macro_f1": best_metric,
                "history": history,
                "config": cfg,
            },
            ckpt_dir / "last.pt",
        )

        should_stop = early.step(val_metrics["macro_f1"])
        if should_stop:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, criterion, device)

    severe_recall = test_metrics["per_class_recall"][3] if len(test_metrics["per_class_recall"]) > 3 else None
    proliferative_recall = test_metrics["per_class_recall"][4] if len(test_metrics["per_class_recall"]) > 4 else None

    report = {
        "best_val_macro_f1": best_metric,
        "test": test_metrics,
        "safety_checks": {
            "severe_recall": severe_recall,
            "proliferative_recall": proliferative_recall,
        },
    }

    save_json(history, output_dir / "history.json")
    save_json(report, output_dir / "report.json")

    print("Training complete.")
    print(f"Best val macro F1: {best_metric:.4f}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test macro recall: {test_metrics['macro_recall']:.4f}")
    print(f"Severe recall: {severe_recall}")
    print(f"Proliferative recall: {proliferative_recall}")


if __name__ == "__main__":
    main()
