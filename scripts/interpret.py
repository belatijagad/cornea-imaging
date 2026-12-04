from argparse import ArgumentParser
from pathlib import Path

import torch
import yaml

from cornea.config import DEFAULT_CONFIG, load_config
from cornea.interpretability.explanation import explain_prediction
from cornea.modeling.classifier import CorneaClassifier
from cornea.preprocessing.cohort import load_manifest
from cornea.preprocessing.dataset import CorneaDataset, make_transforms
from cornea.training.checkpoints import checkpoint_path, load_checkpoint


def main(config_path=None):
    options = yaml.safe_load((DEFAULT_CONFIG if config_path is None else config_path).read_text())["interpret"]
    run = Path(options["run"])
    config = load_config(run / "config.yml")
    frame = load_manifest(run, config)
    index = options["index"]
    if options["image"] is not None:
        path = str((config.data.data_root / options["image"]).resolve())
        index, = frame.index[frame["image_path"].eq(path)]
    if index is None:
        index = frame.index[frame["split"].eq("test")][0] if config.trainer.test_size is not None else 0
    if config.trainer.test_size is not None and frame.iloc[index]["split"] != "test":
        raise ValueError("Choose a test image from the run manifest")

    backbone = options["backbone"] or config.model.backbones[0]
    methods = options["methods"]
    if methods is None:
        methods = ("gradcam", "ig", "shap") if backbone.startswith("resnet") else ("ig", "shap")
    mode = options["mode"]
    fold = int(frame.iloc[index]["fold"]) + 1
    checkpoint = checkpoint_path(run, backbone, mode, fold)

    labels = config.data.labels
    model = CorneaClassifier(
        num_labels=len(labels), freeze_backbone=mode == "frozen", pretrained=False, backbone=backbone,
    )
    saved = load_checkpoint(model, checkpoint)
    if list(saved.get("labels", labels)) != labels:
        raise ValueError("Checkpoint labels do not match the experiment configuration")
    device = options["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval().requires_grad_(False)
    dataset = CorneaDataset(frame, make_transforms(config.transforms), labels)
    output = Path(options["output_dir"]) if options["output_dir"] is not None else run / "interpretability"
    return explain_prediction(
        config, dataset, index, model, output,
        label=options["label"], methods=tuple(dict.fromkeys(methods)),
        steps=options["steps"], shap_grid=options["shap_grid"], shap_samples=options["shap_samples"],
        batch_size=options["batch_size"],
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path)
    main(parser.parse_args().config)
