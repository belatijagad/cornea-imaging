import numpy as np
import torch

from .attribution import grad_cam, grad_cam_plus_plus, integrated_gradients, patch_shap
from .visualization import plot_saliency


def explain_prediction(config, dataset, index, model, output_dir, *, label=None,
                       methods=("gradcam", "ig", "shap"), steps=64, shap_grid=7, shap_samples=32,
                       batch_size=4, outcome=None, recorded_probabilities=None, variant=None):
    row = dataset.frame.iloc[index]
    fold = int(row["fold"]) + 1
    labels = config.data.labels
    backbone = model.backbone_name
    mode = "frozen" if model.freeze_backbone else "unfrozen"
    image, targets = dataset[index]
    image = image.to(next(model.parameters()).device)
    mean = image.new_tensor(config.transforms.mean)[:, None, None]
    std = image.new_tensor(config.transforms.std)[:, None, None]
    baseline = (-mean / std).expand_as(image)
    probabilities = recorded_probabilities
    if probabilities is None:
        with torch.no_grad():
            probabilities = model(image.unsqueeze(0))[0].sigmoid().tolist()
    target = int(np.argmax(probabilities)) if label is None else labels.index(label)
    label = labels[target]
    maps = {}
    if "gradcam" in methods:
        maps["gradcam"] = grad_cam(model, image, target, model.backbone.layer4[-1]).cpu()
    if "gradcampp" in methods:
        maps["gradcampp"] = grad_cam_plus_plus(model, image, target, model.backbone.layer4[-1]).cpu()
    if "ig" in methods:
        maps["ig"] = integrated_gradients(
            model, image, baseline, target, steps=steps, batch_size=batch_size,
        ).sum(dim=0).cpu()
    if "shap" in methods:
        maps["shap"] = patch_shap(
            model, image, baseline, target, grid=shap_grid, samples=shap_samples,
            batch_size=batch_size, seed=config.trainer.seed,
        ).cpu()
    case = {
        "image_path": row["image_path"],
        "input_type": "Masked image" if row.get("preprocessed_path") or dataset.cornea_boxes is not None else "Raw image",
        "fold": fold,
        "split": row.get("split"),
        "label": label,
        "probabilities": dict(zip(labels, probabilities, strict=True)),
        "predicted_labels": [name for name, value in zip(labels, probabilities, strict=True)
                             if value >= config.trainer.threshold],
        "outcome": outcome,
        "reference_labels": [name for name, value in zip(labels, targets.tolist(), strict=True) if value],
    }
    suffix = variant or f"{backbone}-{mode}"
    figure = output_dir / f"case-{index:04d}-{label.replace('_', '-')}-{suffix}.png"
    plot_saliency(
        image, {method: maps[method] for method in methods},
        config.transforms, figure, case, index=index, backbone=backbone, mode=mode,
    )
    print(figure)
    return figure
