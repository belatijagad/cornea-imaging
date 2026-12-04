from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yml"
_DATA_PATHS = ("data_root", "labels_csv", "cornea_boxes_csv", "preprocessed_images_csv")

Precision = Literal["fp16", "bf16", "fp32"]
CheckpointSelection = Literal["best", "final"]


@dataclass
class ModelConfig:
    backbones: list[str]
    pretrained: bool
    freeze_backbone: list[bool]


@dataclass
class TrainingConfig:
    output_dir: Path
    epochs: int
    validation_interval: int
    learning_rate: float
    weight_decay: float
    threshold: float
    seed: int
    folds: int
    batch_size: int
    num_workers: int
    precision: Precision = "fp16"
    embeddings: bool = False
    checkpoint_selection: CheckpointSelection = "best"
    test_size: float | None = None
    cache_resized_images: bool = True
    persistent_workers: bool = False
    channels_last: bool = False
    fused_adamw: bool = False
    compile_backbones: list[str] = field(default_factory=list)
    frozen_feature_cache_dir: Path | None = None

    def __post_init__(self):
        if self.test_size is not None:
            if not 0 < self.test_size < 1:
                raise ValueError("trainer.test_size must be a fraction between 0 and 1")
            if self.checkpoint_selection != "final":
                raise ValueError("A train/test split requires trainer.checkpoint_selection: final")


@dataclass
class DataConfig:
    data_root: Path
    labels_csv: Path | None
    labels: list[str]
    folder_labels: dict[str, list[int]]
    image_extensions: list[str]
    cornea_boxes_csv: Path | None = None
    medsam: bool = False
    preprocessed_images_csv: Path | None = None


@dataclass
class AugmentConfig:
    horizontal_flip_probability: float
    rotation_degrees: float


@dataclass
class TransformsConfig:
    image_size: int
    mean: list[float]
    std: list[float]
    augment: AugmentConfig


@dataclass
class ExperimentConfig:
    model: ModelConfig
    trainer: TrainingConfig
    data: DataConfig
    transforms: TransformsConfig

    def save(self, path):
        values = asdict(self)
        values["trainer"]["output_dir"] = str(self.trainer.output_dir)
        if self.trainer.frozen_feature_cache_dir is not None:
            values["trainer"]["frozen_feature_cache_dir"] = str(self.trainer.frozen_feature_cache_dir)
        for key in _DATA_PATHS:
            if values["data"][key] is not None:
                values["data"][key] = str(values["data"][key])
        Path(path).write_text(yaml.safe_dump(values, sort_keys=False))


def load_config(path=None):
    values = yaml.safe_load((DEFAULT_CONFIG if path is None else Path(path)).read_text())
    data = values["data"]
    trainer = values["trainer"]
    transforms = values.setdefault("transforms", {})
    augment = transforms.setdefault("augment", {})
    for section, keys in (
        (trainer, ("folds", "batch_size", "num_workers")),
        (transforms, ("image_size", "mean", "std")),
        (augment, ("horizontal_flip_probability", "rotation_degrees")),
    ):
        for key in keys:
            if key in data:
                section.setdefault(key, data.pop(key))
    old_source = data.pop("image_source", None)
    if old_source in ("raw", "preprocessed", "medsam", "cornea_boxes"):
        data["medsam"] = old_source == "medsam"
        if old_source != "cornea_boxes":
            data.pop("cornea_boxes_csv", None)
        if old_source != "preprocessed":
            data.pop("preprocessed_images_csv", None)
    for key in _DATA_PATHS:
        if data.get(key) is not None:
            data[key] = Path(data[key])
    trainer["output_dir"] = Path(trainer["output_dir"])
    if trainer.get("frozen_feature_cache_dir") is not None:
        trainer["frozen_feature_cache_dir"] = Path(trainer["frozen_feature_cache_dir"])
    transforms["augment"] = AugmentConfig(**augment)
    model = values["model"]
    if isinstance(model["freeze_backbone"], bool):
        model["freeze_backbone"] = [model["freeze_backbone"]]
    return ExperimentConfig(
        model=ModelConfig(**model),
        trainer=TrainingConfig(**trainer),
        data=DataConfig(**data),
        transforms=TransformsConfig(**transforms),
    )
