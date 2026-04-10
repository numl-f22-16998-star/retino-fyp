from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

CLASS_MAP: Dict[str, int] = {
    "0_No_DR": 0,
    "1_Mild": 1,
    "2_Moderate": 2,
    "3_Severe": 3,
    "4_Proliferative_DR": 4,
}


def infer_patient_id(file_path: Path) -> str:
    # Patient id is the prefix before first underscore, e.g. 13633_right.jpg
    return file_path.stem.split("_")[0]


def infer_eye_side(file_path: Path) -> str:
    name = file_path.stem.lower()
    if "_left" in name:
        return "left"
    if "_right" in name:
        return "right"
    return "unknown"


def scan_dataset(dataset_root: str | Path) -> pd.DataFrame:
    root = Path(dataset_root)
    records = []

    for class_name, label in CLASS_MAP.items():
        class_dir = root / class_name
        if not class_dir.exists():
            continue

        for img_path in class_dir.rglob("*.jpg"):
            records.append(
                {
                    "image_path": str(img_path.resolve()),
                    "label": label,
                    "label_name": class_name,
                    "patient_id": infer_patient_id(img_path),
                    "eye": infer_eye_side(img_path),
                    "filename": img_path.name,
                }
            )

    if not records:
        raise ValueError("No JPG images found under class folders.")

    df = pd.DataFrame(records)
    return df


def _patient_table(df: pd.DataFrame) -> pd.DataFrame:
    # For stratification we assign one label per patient via mode over images.
    patient_label = (
        df.groupby("patient_id")["label"]
        .agg(lambda x: int(x.mode().iloc[0]))
        .reset_index()
        .rename(columns={"label": "patient_label"})
    )
    return patient_label


def make_patient_level_split(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be < 1.0")

    patients = _patient_table(df)
    train_val_patients, test_patients = train_test_split(
        patients,
        test_size=test_size,
        random_state=seed,
        stratify=patients["patient_label"],
    )

    adjusted_val_size = val_size / (1.0 - test_size)

    train_patients, val_patients = train_test_split(
        train_val_patients,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=train_val_patients["patient_label"],
    )

    train_ids = set(train_patients["patient_id"].tolist())
    val_ids = set(val_patients["patient_id"].tolist())
    test_ids = set(test_patients["patient_id"].tolist())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    return {
        "train": df[df["patient_id"].isin(train_ids)].reset_index(drop=True),
        "val": df[df["patient_id"].isin(val_ids)].reset_index(drop=True),
        "test": df[df["patient_id"].isin(test_ids)].reset_index(drop=True),
    }


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in splits.items():
        split_df.to_csv(out_path / f"{split_name}.csv", index=False)


def build_transforms(image_size: int, is_train: bool, aug_cfg: dict | None = None):
    if aug_cfg is None:
        aug_cfg = {}

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=float(aug_cfg.get("hflip_prob", 0.5))),
                transforms.RandomRotation(degrees=float(aug_cfg.get("rotation_degrees", 10))),
                transforms.ColorJitter(
                    brightness=float(aug_cfg.get("brightness", 0.15)),
                    contrast=float(aug_cfg.get("contrast", 0.15)),
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class RetinoDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = int(row["label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def compute_class_weights(labels: pd.Series, num_classes: int) -> torch.Tensor:
    counts = labels.value_counts().to_dict()
    total = len(labels)
    weights = []
    for class_id in range(num_classes):
        class_count = counts.get(class_id, 1)
        weights.append(total / (num_classes * class_count))
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(labels: pd.Series) -> WeightedRandomSampler:
    counts = labels.value_counts().to_dict()
    sample_weights = labels.map(lambda y: 1.0 / counts[int(y)]).values
    sample_weights = torch.tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
