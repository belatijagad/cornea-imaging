import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(targets, probabilities, labels, threshold=0.5, *, decisions=None):
    if decisions is None:
        decisions = (probabilities >= threshold).astype(int)
    classes = [1] if len(labels) == 1 else range(len(labels))
    matrices = multilabel_confusion_matrix(targets, decisions, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, decisions, labels=classes, average=None, zero_division=0
    )
    rows = []
    for i, label in enumerate(labels):
        tn, fp = matrices[i, 0]
        has_both = np.unique(targets[:, i]).size == 2
        rows.append({
            "label": label,
            "precision": precision[i],
            "sensitivity": recall[i] if support[i] else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "f1": f1[i],
            "positives": int(support[i]),
            "auroc": roc_auc_score(targets[:, i], probabilities[:, i]) if has_both else np.nan,
            "average_precision": average_precision_score(targets[:, i], probabilities[:, i])
            if has_both else np.nan,
        })
    return pd.DataFrame(rows), matrices
