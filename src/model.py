"""
LightningModule — defines the model architecture, loss, optimiser, and
metric logging for all stages (train / val / test).

Architecture: configurable MLP for tabular data.
Swap in a CNN / Transformer by replacing MLPClassifier with your own nn.Module.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import Accuracy, F1Score, AUROC


# ─────────────────────────────────────────────────────────────────────────────
# Architecture
# ─────────────────────────────────────────────────────────────────────────────

class MLPClassifier(nn.Module):
    """Fully-connected classifier with BatchNorm + Dropout between layers."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] = (256, 128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_d, out_d in zip(dims[:-1], dims[1:]):
            layers += [
                nn.Linear(in_d, out_d),
                nn.BatchNorm1d(out_d),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
        layers.append(nn.Linear(dims[-1], num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# LightningModule
# ─────────────────────────────────────────────────────────────────────────────

class Classifier(L.LightningModule):
    """
    Wraps MLPClassifier with training / val / test steps and metric logging.

    All hyperparameters are saved automatically via save_hyperparameters()
    so MLflow / W&B can read them without extra boilerplate.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] = (256, 128, 64),
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_patience: int = 3,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model = MLPClassifier(input_dim, num_classes, hidden_dims, dropout)
        self.loss_fn = nn.CrossEntropyLoss()

        task = "multiclass" if num_classes > 2 else "binary"
        metric_kwargs = dict(task=task, num_classes=num_classes)

        self.train_acc  = Accuracy(**metric_kwargs)
        self.val_acc    = Accuracy(**metric_kwargs)
        self.test_acc   = Accuracy(**metric_kwargs)
        self.test_f1    = F1Score(**metric_kwargs, average="macro")
        self.test_auroc = AUROC(**metric_kwargs, average="macro")

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    # ── Training ──────────────────────────────────────────────────────────────

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = logits.argmax(dim=-1)
        self.train_acc(preds, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc",  self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    # ── Validation ────────────────────────────────────────────────────────────

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = logits.argmax(dim=-1)
        self.val_acc(preds, y)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/acc",  self.val_acc, on_epoch=True, prog_bar=True)

    # ── Test ──────────────────────────────────────────────────────────────────

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        preds  = logits.argmax(dim=-1)
        probs  = logits.softmax(dim=-1)
        self.test_acc(preds, y)
        self.test_f1(preds, y)
        self.test_auroc(probs, y)

    def on_test_epoch_end(self) -> None:
        metrics = {
            "test/acc":   self.test_acc.compute().item(),
            "test/f1":    self.test_f1.compute().item(),
            "test/auroc": self.test_auroc.compute().item(),
        }
        self.log_dict(metrics)

        # Write metrics to disk for DVC to track
        out = Path("experiments/metrics/train_metrics.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2))

    # ── Optimiser & scheduler ─────────────────────────────────────────────────

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            patience=self.hparams.scheduler_patience,
            factor=0.5,
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
        }
