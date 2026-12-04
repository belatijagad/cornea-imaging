from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from tqdm.auto import tqdm

from cornea.config import CheckpointSelection, Precision

from .checkpoints import CheckpointStore, load_checkpoint
from .metrics import classification_metrics
from .visualization import plot_specificity

METRIC_COLUMNS = ["precision", "sensitivity", "specificity", "f1", "auroc", "average_precision"]


@dataclass
class TrainerConfig:
    epochs: int = 50
    learning_rate: float = 1e-4
    output_dir: Path = Path("outputs")
    threshold: float = 0.5
    weight_decay: float = 1e-4
    validation_interval: int = 5
    precision: Precision = "fp16"
    backbone_dir: Path | None = None
    checkpoint_selection: CheckpointSelection = "best"
    evaluation: str = "val"


class Trainer:
    def __init__(self, model, config, train_dataloader, val_dataloader):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = config.precision if self.device.type == "cuda" else "fp32"
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 precision is not supported by this CUDA device; use fp16")
        self.amp_enabled = self.precision != "fp32"
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.model = model.to(self.device)
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.output_dir / f"{config.checkpoint_selection}.pt"
        self.checkpoints = CheckpointStore(self.model, self.checkpoint_path, config.backbone_dir)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=config.learning_rate, weight_decay=config.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")
        print(f"Device: {self.device} | Precision: {self.precision} (requested: {config.precision})")

    def _run_epoch(self, loader, training=False, description="Val"):
        self.model.train(training)
        total_loss, seen = 0.0, 0
        targets_list, probabilities_list = [], []
        progress = tqdm(loader, desc=description, leave=False)
        use_amp = self.amp_enabled and training
        for images, targets in progress:
            images, targets = images.to(self.device), targets.to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                    enabled=use_amp):
                    logits = self.model(images)
                    loss = self.criterion(logits, targets)
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            seen += images.size(0)
            total_loss += loss.item() * images.size(0)
            progress.set_postfix(loss=f"{total_loss / seen:.4f}")
            if not training:
                targets_list.append(targets.cpu().numpy())
                probabilities_list.append(logits.detach().float().sigmoid().cpu().numpy())
        if training:
            return total_loss / seen
        return total_loss / seen, np.concatenate(targets_list), np.concatenate(probabilities_list)

    def train(self, *, specificity_path=None):
        best_loss = float("inf")
        selected = None
        history = []
        validation_metrics = []
        labels = list(self.val_dataloader.dataset.label_col)
        threshold = self.config.threshold
        use_best = self.config.checkpoint_selection == "best"
        evaluation = self.config.evaluation
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_epoch(
                self.train_dataloader, training=True, description=f"Train {epoch}/{self.config.epochs}"
            )
            val_loss = None
            save = False
            row = {"epoch": epoch, "train_loss": train_loss,
                   **{f"{evaluation}_macro_{name}": None for name in METRIC_COLUMNS}}
            if epoch == self.config.epochs or (use_best and epoch % self.config.validation_interval == 0):
                val_loss, targets, probabilities = self._run_epoch(self.val_dataloader, description=evaluation.title())
                decisions = (probabilities >= threshold).astype(int)
                metrics, _ = classification_metrics(targets, probabilities, labels, decisions=decisions)
                validation_metrics.append(metrics.assign(
                    epoch=epoch, threshold=threshold, **{f"{evaluation}_loss": val_loss},
                ))
                row.update({f"{evaluation}_macro_{name}": metrics[name].mean() for name in METRIC_COLUMNS})
                save = val_loss < best_loss if use_best else True
            row[f"{evaluation}_loss"] = val_loss
            history.append(row)
            tqdm.write(
                f"Epoch {epoch:02d}/{self.config.epochs} | train loss: {train_loss:.4f}"
                + (f" | {evaluation} loss: {val_loss:.4f}" if val_loss is not None else "")
                + (f" | specificity: {row[f'{evaluation}_macro_specificity']:.4f}" if val_loss is not None else "")
                + (" | saved" if save else "")
            )
            if save:
                best_loss = val_loss
                self.checkpoints.save({
                    "epoch": epoch, f"{evaluation}_loss": val_loss,
                    "labels": labels,
                    "threshold": threshold,
                    "backbone": getattr(self.model, "backbone_name", None),
                    "freeze_backbone": getattr(self.model, "freeze_backbone", None),
                    "precision": self.precision,
                })
                selected = (epoch, val_loss, metrics, probabilities, decisions)
        pd.DataFrame(history).to_csv(self.output_dir / "history.csv", index=False)
        validation_metrics = pd.concat(validation_metrics, ignore_index=True)
        metrics_file = "test_metrics.csv" if evaluation == "test" else "validation_metrics.csv"
        validation_metrics.to_csv(self.output_dir / metrics_file, index=False)
        plot_specificity(
            validation_metrics, specificity_path or self.output_dir / "specificity.png", threshold,
        )
        if selected is None:
            raise RuntimeError("Training did not select a checkpoint")
        return self._evaluation_result(labels, *selected)

    def eval(self):
        saved = load_checkpoint(self.model, self.checkpoint_path)
        val_loss, targets, probabilities = self._run_epoch(
            self.val_dataloader, description=self.config.evaluation.title(),
        )
        labels = saved["labels"]
        decisions = (probabilities >= saved["threshold"]).astype(int)
        metrics, _ = classification_metrics(targets, probabilities, labels, decisions=decisions)
        return self._evaluation_result(labels, saved["epoch"], val_loss, metrics, probabilities, decisions)

    def _evaluation_result(self, labels, epoch, val_loss, metrics, probabilities, decisions):
        print(f"{self.config.checkpoint_selection.capitalize()} epoch: {epoch} | {self.config.evaluation} loss: {val_loss:.4f}")
        print(metrics.round(4).to_string(index=False))
        predictions = self.val_dataloader.dataset.frame[["image_path", *labels]].copy()
        for i, label in enumerate(labels):
            predictions[f"{label}_probability"] = probabilities[:, i]
            predictions[f"{label}_prediction"] = decisions[:, i]
        return metrics, predictions
