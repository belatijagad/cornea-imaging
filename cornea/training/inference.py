from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from cornea.modeling.classifier import CorneaClassifier
from cornea.preprocessing.dataset import CorneaDataset, make_transforms

from .checkpoints import load_checkpoint


def load_embeddings(frame, config, backbone, checkpoint, cache):
    cached = cache.exists()
    if cached:
        features = np.load(cache)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CorneaClassifier(
            num_labels=len(config.data.labels), pretrained=checkpoint is None, backbone=backbone,
        )
        if checkpoint is not None:
            load_checkpoint(model, checkpoint)
        model.to(device).eval()
        loader = DataLoader(
            CorneaDataset(frame, make_transforms(config.transforms), config.data.labels),
            batch_size=config.trainer.batch_size, num_workers=config.trainer.num_workers,
        )
        print(f"Extracting {backbone} features on {device}", flush=True)
        with torch.inference_mode():
            features = np.concatenate([
                model.backbone(images.to(device)).float().cpu().numpy()
                for images, _ in loader
            ])
    if features.ndim != 2 or len(features) != len(frame) or not np.isfinite(features).all():
        raise ValueError(f"Embeddings must contain one finite feature vector per manifest row: {cache}")
    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                np.save(file, features)
                file.close()
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
    return features
