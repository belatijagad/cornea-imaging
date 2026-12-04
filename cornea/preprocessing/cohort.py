import re
from collections import defaultdict
from hashlib import sha256

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def process_data(data_root, labels_csv, labels, folder_labels, image_extensions):
    if labels_csv is not None:
        frame = pd.read_csv(labels_csv, dtype={"patient_id": "string"})
    else:
        rows = []
        for folder, targets in folder_labels.items():
            target_labels = dict(zip(labels, targets, strict=True))
            for path in sorted((data_root / folder).rglob("*")):
                if path.is_file() and path.suffix.lower() in image_extensions:
                    prefix = re.split(
                        r"\d|\b(?:fu|follow|od|os|kanan|kiri|nrm|copy)\b", path.stem.lower(), maxsplit=1
                    )[0]
                    rows.append({
                        "image_path": str(path.relative_to(data_root)),
                        "patient_id": re.sub(r"[^a-z]+", " ", prefix).strip(),
                        **target_labels,
                    })
        frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("The training cohort contains no images")
    required = {"image_path", "patient_id", *labels}
    if missing := required - set(frame.columns):
        raise ValueError(f"Training cohort is missing columns: {', '.join(sorted(missing))}")
    for name in ("image_path", "patient_id"):
        frame[name] = frame[name].astype("string").str.strip()
        if frame[name].fillna("").eq("").any():
            raise ValueError(f"Training cohort requires a non-empty {name} for every image")
    if not frame[labels].isin([0, 1]).all().all():
        raise ValueError("Training targets must be binary (0 or 1)")
    frame[labels] = frame[labels].astype(int)
    frame["image_path"] = frame["image_path"].map(lambda p: str((data_root / p).resolve()))
    return frame


def assign_folds(frame, labels, n_splits=5, seed=42):
    frame = frame.reset_index(drop=True).copy()
    if frame["patient_id"].nunique() < n_splits:
        raise ValueError(f"At least {n_splits} patient groups are required for cross-validation")
    strata = frame[labels].astype(int).astype(str).agg("".join, axis=1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(splitter.split(frame, strata, frame["patient_id"])):
        frame.loc[frame.index[val_idx], "fold"] = fold
    if frame["fold"].nunique() != n_splits:
        raise ValueError(f"The cohort did not produce {n_splits} non-empty folds")
    frame["fold"] = frame["fold"].astype(int)
    return frame


def assign_train_test(frame, labels, test_size, seed):
    frame = frame.reset_index(drop=True).copy()
    strata = pd.get_dummies(frame[labels].astype(str).agg("".join, axis=1)).to_numpy(dtype=int)
    totals = strata.sum(axis=0)
    expected = totals * test_size
    splitter = GroupShuffleSplit(n_splits=128, test_size=test_size, random_state=seed)
    best_score = np.inf
    for _, test_indices in splitter.split(frame, groups=frame["patient_id"]):
        counts = strata[test_indices].sum(axis=0)
        size_error = abs(len(test_indices) / len(frame) - test_size)
        balance_error = np.mean(np.abs(counts - expected) / totals)
        score = size_error + balance_error
        if score < best_score:
            best_score = score
            best_indices = test_indices
    frame["split"] = "train"
    frame["fold"] = -1
    frame.loc[best_indices, ["split", "fold"]] = ["test", 0]
    return frame


def deduplicate_images(frame, labels):
    frame = frame.sort_values("image_path", kind="stable").reset_index(drop=True)
    hashes = []
    for path in frame["image_path"]:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            digest = sha256(str(image.size).encode())
            digest.update(image.tobytes())
        hashes.append(digest.hexdigest())
    frame["image_sha256"] = hashes

    aliases = defaultdict(set)
    duplicates = []
    for digest, copies in frame[frame["image_sha256"].duplicated(keep=False)].groupby("image_sha256"):
        if len(copies[labels].drop_duplicates()) != 1:
            raise ValueError(f"Identical images have conflicting labels: {copies['image_path'].tolist()}")
        retained = copies.iloc[0]
        for copy in copies.iloc[1:].itertuples():
            aliases[retained.patient_id].add(copy.patient_id)
            aliases[copy.patient_id].add(retained.patient_id)
            duplicates.append({
                "image_sha256": digest,
                "image_path": copy.image_path,
                "patient_id": copy.patient_id,
                "retained_image_path": retained.image_path,
                "retained_patient_id": retained.patient_id,
            })

    canonical = {}
    for patient in aliases:
        if patient in canonical:
            continue
        connected = {patient}
        pending = [patient]
        while pending:
            neighbors = aliases[pending.pop()] - connected
            connected.update(neighbors)
            pending.extend(neighbors)
        canonical.update(dict.fromkeys(connected, min(connected)))

    cohort = frame.drop_duplicates("image_sha256").reset_index(drop=True)
    cohort["source_patient_id"] = cohort["patient_id"]
    cohort["patient_id"] = cohort["patient_id"].replace(canonical)
    return cohort, duplicates


def load_manifest(run, config):
    frame = pd.read_csv(run / "manifest.csv", dtype={"patient_id": "string"})
    frame["image_path"] = frame["image_path"].map(lambda path: str((config.data.data_root / path).resolve()))
    if "preprocessed_path" in frame:
        frame["preprocessed_path"] = frame["preprocessed_path"].map(lambda path: str((run / path).resolve()))
    return frame
