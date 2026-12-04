import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from cornea.config import load_config
from cornea.plot_style import MODE_NAMES
from cornea.preprocessing.cohort import load_manifest
from cornea.training.metrics import classification_metrics

from .plots import plot_sweep
from .plots.confusion import plot_class_confusion_matrix


def write_sweep_report(config, frame, results):
    output = config.trainer.output_dir
    labels = config.data.labels
    fold_metrics, fold_predictions = zip(*results, strict=True)
    metrics = pd.concat(fold_metrics, ignore_index=True)
    predictions = pd.concat(fold_predictions, ignore_index=True)
    holdout = config.trainer.test_size is not None
    metrics.to_csv(output / ("test_metrics.csv" if holdout else "fold_metrics.csv"), index=False)
    predictions.to_csv(output / ("test_predictions.csv" if holdout else "out_of_fold_predictions.csv"), index=False)
    majority_labels = []
    for fold in range(1 if holdout else config.trainer.folds):
        label_sets, counts = np.unique(frame.loc[frame["fold"] != fold, labels].to_numpy(),
                                       axis=0, return_counts=True)
        majority_labels.append(label_sets[counts.argmax()])
    majority_by_fold = np.stack(majority_labels)
    pooled = []
    for (backbone, freeze), group in predictions.groupby(["backbone", "freeze_backbone"], sort=False):
        targets = group[labels].to_numpy()
        scores = group[[f"{label}_probability" for label in labels]].to_numpy()
        decisions = group[[f"{label}_prediction" for label in labels]].to_numpy()
        baseline = majority_by_fold[group["fold"].to_numpy() - 1]
        pooled_labels, _ = classification_metrics(targets, scores, labels, decisions=decisions)
        pooled.append({
            "backbone": backbone,
            "freeze_backbone": freeze,
            "images": len(group),
            "macro_auroc": pooled_labels["auroc"].mean(),
            "macro_average_precision": pooled_labels["average_precision"].mean(),
            "macro_f1": pooled_labels["f1"].mean(),
            "exact_match_accuracy": accuracy_score(targets, decisions),
            "majority_baseline_accuracy": accuracy_score(targets, baseline),
        })
    pd.DataFrame(pooled).to_csv(output / "pooled_metrics.csv", index=False)
    if holdout:
        summary = metrics.drop(columns="fold")
    else:
        summary = metrics.drop(columns=["fold", "positives"]).groupby(
            ["backbone", "freeze_backbone", "label"]
        ).agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary = summary.reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    plot_sweep(metrics, predictions, labels, output / "plots", config.trainer.threshold, holdout=holdout)


def regenerate_plots(run):
    run = Path(run)
    config = load_config(run / "config.yml")
    output = run / "plots"
    holdout = config.trainer.test_size is not None
    plot_sweep(
        pd.read_csv(run / ("test_metrics.csv" if holdout else "fold_metrics.csv")),
        pd.read_csv(run / ("test_predictions.csv" if holdout else "out_of_fold_predictions.csv")),
        config.data.labels, output, config.trainer.threshold, holdout=holdout,
    )
    return output


def _classification_metrics(actual, predicted, targets, scores, classes):
    present = (targets.min(axis=0) != targets.max(axis=0))
    macro_auroc = roc_auc_score(targets[:, present], scores[:, present], average="macro") if present.any() else np.nan
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", labels=classes, zero_division=0),
        "macro_auroc": macro_auroc,
    }


def write_classification_report(actual, predicted, names, out, title):
    classes = range(len(names))
    report = classification_report(actual, predicted, labels=classes, target_names=names,
                                   output_dict=True, zero_division=0)
    report = pd.DataFrame(report).T
    report.to_csv(out / "classification_report.csv")
    matrix = confusion_matrix(actual, predicted, labels=classes)
    pd.DataFrame(matrix, index=names, columns=names).to_csv(out / "confusion_matrix.csv")
    plot_class_confusion_matrix(matrix, names, out / "confusion_matrix.png", title)
    return report


def summarize_multiclass(run):
    run = Path(run)
    config = load_config(run / "config.yml")
    labels = config.data.labels
    names = np.array(["Other" if label == "viral_other" else label.replace("_", " ").title() for label in labels])
    manifest = load_manifest(run, config)
    if manifest.groupby("patient_id")["fold"].nunique().gt(1).any():
        raise ValueError("Multiclass evaluation requires patient groups confined to one fold")
    holdout = config.trainer.test_size is not None
    predictions_file = "test_predictions.csv" if holdout else "out_of_fold_predictions.csv"
    if holdout:
        training_targets = manifest.loc[manifest["split"].eq("train"), labels]
        training_counts = training_targets.loc[training_targets.sum(axis=1).eq(1)].sum()
        manifest = manifest.loc[manifest["split"].eq("test")]
    predictions = pd.read_csv(run / predictions_file)
    groups = predictions.groupby(["backbone", "freeze_backbone"], sort=False)
    output = run / "multiclass"
    for (backbone, freeze), frame in groups:
        aligned = frame.merge(manifest[["image_path", "fold", *labels]], on="image_path",
                              validate="one_to_one", suffixes=("", "_manifest"))
        if len(aligned) != len(frame) or len(frame) != len(manifest) or not aligned["fold"].eq(aligned["fold_manifest"] + 1).all():
            raise ValueError(f"Predictions do not align with manifest folds for {backbone}")
        if any(not aligned[label].eq(aligned[f"{label}_manifest"]).all() for label in labels):
            raise ValueError(f"Prediction targets do not match the manifest for {backbone}")
        cases = frame.loc[frame[labels].sum(axis=1).eq(1)]
        if cases.empty:
            raise ValueError(f"No single-label cases for {backbone}")
        mode = MODE_NAMES[freeze]
        destination = output if len(groups) == 1 else output / backbone / mode.lower()
        targets = cases[labels].to_numpy()
        scores = cases[[f"{label}_probability" for label in labels]].to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Multiclass probabilities must be finite")
        actual, predicted = targets.argmax(axis=1), scores.argmax(axis=1)
        classes = range(len(labels))
        destination.mkdir(parents=True, exist_ok=True)
        cases.assign(true_class=names[actual], predicted_class=names[predicted]).to_csv(
            destination / predictions_file, index=False,
        )
        fold_metrics = []
        for fold, positions in cases.groupby("fold").indices.items():
            metrics = _classification_metrics(actual[positions], predicted[positions], targets[positions], scores[positions], classes)
            fold_metrics.append({"fold": int(fold), "images": len(positions), **metrics})
        fold_metrics = pd.DataFrame(fold_metrics)
        fold_metrics.to_csv(destination / ("test_metrics.csv" if holdout else "fold_metrics.csv"), index=False)
        scores_by_fold = fold_metrics.drop(columns=["fold", "images"])
        summary = scores_by_fold if holdout else scores_by_fold.agg(["mean", "std"])
        summary.to_csv(destination / "summary.csv", index=not holdout)
        write_classification_report(actual, predicted, names, destination, f"{backbone} · {mode}")
        if holdout:
            baseline_accuracy = float(targets[:, training_counts.to_numpy().argmax()].mean()) if training_counts.sum() else None
        else:
            baseline_accuracy = float(np.bincount(actual).max() / len(cases))
        pooled = {
            "images": len(cases), **_classification_metrics(actual, predicted, targets, scores, classes),
            "majority_baseline_accuracy": baseline_accuracy,
            "prediction_rule": "Argmax of sigmoid probabilities on single-label images.",
            "evaluation": (
                ("Predictions from one patient-grouped test split. " if holdout
                 else "Pooled held-out predictions from patient-grouped folds. ")
                + ("Checkpoints saved at the final epoch." if config.trainer.checkpoint_selection == "final"
                   else "Checkpoints selected by validation loss.")
            ),
        }
        if np.isnan(pooled["macro_auroc"]):
            pooled["macro_auroc"] = None
        (destination / "pooled_metrics.json").write_text(json.dumps(pooled, indent=2))
        print(fold_metrics.round(4).to_string(index=False))
    return output
