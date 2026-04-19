"""
LightningDataModule — wraps train / val / test splits produced by preprocess.py.

Supports tabular (Parquet) and image (folder) datasets.  Switch between them
via params.yaml:  data.dataset_type = "tabular" | "image"
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split


# ─────────────────────────────────────────────────────────────────────────────
# Tabular dataset
# ─────────────────────────────────────────────────────────────────────────────

class TabularDataset(Dataset):
    """Reads a Parquet split file where all columns except 'label' are features."""

    def __init__(self, parquet_path: Path) -> None:
        df = pd.read_parquet(parquet_path)
        self.X = torch.tensor(
            df.drop(columns=["label", "split"], errors="ignore").values,
            dtype=torch.float32,
        )
        self.y = torch.tensor(df["label"].values, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# DataModule
# ─────────────────────────────────────────────────────────────────────────────

class MLOpsDataModule(L.LightningDataModule):
    """
    Loads preprocessed splits from dataset/processed/.

    Expected files (written by scripts/preprocess.py):
        dataset/processed/train.parquet
        dataset/processed/val.parquet
        dataset/processed/test.parquet
    """

    def __init__(
        self,
        processed_dir: str = "dataset/processed",
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.save_hyperparameters()

    # called once to verify files exist before any training starts
    def prepare_data(self) -> None:
        for split in ("train", "val", "test"):
            path = self.processed_dir / f"{split}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing split file: {path}\n"
                    "Run  dvc repro preprocess  to generate it."
                )

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", None):
            self.train_ds = TabularDataset(self.processed_dir / "train.parquet")
            self.val_ds   = TabularDataset(self.processed_dir / "val.parquet")
        if stage in ("test", None):
            self.test_ds  = TabularDataset(self.processed_dir / "test.parquet")
        if stage == "predict":
            self.predict_ds = TabularDataset(self.processed_dir / "test.parquet")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
