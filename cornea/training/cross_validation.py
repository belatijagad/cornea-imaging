import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from cornea.modeling.classifier import CorneaClassifier
from cornea.plot_style import MODE_NAMES
from cornea.preprocessing.dataset import CorneaDataset, make_transforms

from .trainer import Trainer, TrainerConfig


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def run_backbone(config, frame, backbone, freeze_backbone, *, resized_images=None):
    mode = MODE_NAMES[freeze_backbone].lower()
    output_dir = config.trainer.output_dir
    plots = output_dir / "plots" / "training" / backbone / mode
    holdout = config.trainer.test_size is not None
    fold_count = 1 if holdout else config.trainer.folds
    for fold in range(fold_count):
        seed_everything(config.trainer.seed + fold)
        train_df = frame[frame["fold"] != fold]
        val_df = frame[frame["fold"] == fold]
        stage = "Train/test split" if holdout else f"Fold {fold + 1}/{fold_count}"
        evaluation = "test" if holdout else "val"
        print(f"{backbone} ({mode}) | {stage} | train: {len(train_df)} | {evaluation}: {len(val_df)}")
        loaders = []
        for part, training in [(train_df, True), (val_df, False)]:
            loaders.append(DataLoader(
                CorneaDataset(part, make_transforms(config.transforms, training), config.data.labels,
                              resized_images=resized_images),
                batch_size=config.trainer.batch_size, shuffle=training, num_workers=config.trainer.num_workers,
                persistent_workers=config.trainer.persistent_workers and config.trainer.num_workers > 0,
                pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker,
                generator=torch.Generator().manual_seed(config.trainer.seed + fold),
            ))
        model = CorneaClassifier(
            num_labels=len(config.data.labels), freeze_backbone=freeze_backbone,
            pretrained=config.model.pretrained, backbone=backbone,
        )
        trainer_config = TrainerConfig(
            epochs=config.trainer.epochs, learning_rate=config.trainer.learning_rate,
            validation_interval=config.trainer.validation_interval,
            precision=config.trainer.precision,
            weight_decay=config.trainer.weight_decay, threshold=config.trainer.threshold,
            checkpoint_selection=config.trainer.checkpoint_selection,
            evaluation=evaluation,
            channels_last=config.trainer.channels_last,
            fused_adamw=config.trainer.fused_adamw,
            compile_model=backbone in config.trainer.compile_backbones,
            frozen_feature_cache_dir=config.trainer.frozen_feature_cache_dir,
            output_dir=output_dir / "folds" / backbone / mode / f"fold_{fold + 1}",
            backbone_dir=output_dir / "folds" / "backbones",
        )
        trainer = Trainer(model, trainer_config, *loaders)
        metrics, predictions = trainer.train(specificity_path=plots / f"fold_{fold + 1}.png")
        identifiers = {"fold": fold + 1, "backbone": backbone, "freeze_backbone": freeze_backbone}
        del trainer, model, loaders
        yield metrics.assign(**identifiers), predictions.assign(**identifiers)
