from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from tqdm.auto import tqdm

from cornea.config import CheckpointSelection, Precision
from cornea.modeling.classifier import CorneaClassifier

from .checkpoints import CheckpointStore, FrozenFeatureCache, load_checkpoint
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
    channels_last: bool = False
    fused_adamw: bool = False
    compile_model: bool = False
    frozen_feature_cache_dir: Path | None = None


class Trainer:
    def __init__(self, model, config, train_dataloader, val_dataloader):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = config.precision if self.device.type == "cuda" else "fp32"
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 precision is not supported by this CUDA device; use fp16")
        self.amp_enabled = self.precision != "fp32"
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        cuda = self.device.type == "cuda"
        self.layout = torch.channels_last if cuda and config.channels_last else torch.contiguous_format
        self.model = model.to(self.device, memory_format=self.layout)
        self.feature_cache = None
        if config.frozen_feature_cache_dir is not None and isinstance(model, CorneaClassifier) and model.freeze_backbone:
            self.feature_cache = FrozenFeatureCache(model.backbone, config.frozen_feature_cache_dir,
                                                    self.device, self.layout)
        self.compiled_model = (
            torch.compile(self.model, dynamic=False)
            if cuda and config.compile_model and self.feature_cache is None else None
        )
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
            fused=True if cuda and config.fused_adamw else None,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")
        print(f"Device: {self.device} | Precision: {self.precision} (requested: {config.precision})")

    def _run_epoch(self, loader, training=False, description="Val"):
        self.model.train(training)
        losses, sizes, targets_list, probabilities_list = [], [], [], []
        use_amp = self.amp_enabled and training
        asynchronous = self.device.type == "cuda"
        batch_size = getattr(loader, "batch_size", None)
        with torch.enable_grad() if training else torch.inference_mode():
            for images, targets in tqdm(loader, desc=description, leave=False):
                sizes.append(len(images))
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    targets_list.append(targets)
                targets = targets.to(self.device, non_blocking=asynchronous)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                    enabled=use_amp):
                    if self.feature_cache is not None:
                        logits = self.model.classifier(self.feature_cache.features(images))
                    else:
                        forward = (self.compiled_model
                                   if training and self.compiled_model is not None and len(images) == batch_size
                                   else self.model)
                        layout = self.layout if images.ndim == 4 else torch.contiguous_format
                        logits = forward(images.to(self.device, non_blocking=asynchronous, memory_format=layout))
                    loss = self.criterion(logits, targets)
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                losses.append(loss.detach())
                if not training:
                    probabilities_list.append(logits.float().sigmoid())
        total_loss = sum(value * size for value, size in zip(torch.stack(losses).cpu().tolist(), sizes, strict=True))
        average_loss = total_loss / sum(sizes)
        if training:
            return average_loss
        return average_loss, torch.cat(targets_list).cpu().numpy(), torch.cat(probabilities_list).cpu().numpy()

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
