import tempfile
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from cornea.benchmark.reports import write_sweep_report
from cornea.config import load_config
from cornea.plot_style import MODE_NAMES
from cornea.preprocessing.cohort import (
    assign_folds,
    assign_train_test,
    deduplicate_images,
    process_data,
)
from cornea.preprocessing.dataset import cache_resized_images
from cornea.preprocessing.image_preparation import (
    CORNEA_BOX_COLUMNS,
    attach_cornea_boxes,
    attach_preprocessed_images,
    generate_preprocessed_images,
)
from cornea.training.cross_validation import run_backbone, seed_everything


def create_sweep_directory(output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y%m%d_%H%M%S")
    return Path(tempfile.mkdtemp(prefix=f"sweep_{timestamp}_", dir=output_root))


def main(config_path=None):
    config = load_config(config_path)
    seed_everything(config.trainer.seed)
    frame = process_data(
        config.data.data_root, config.data.labels_csv, config.data.labels,
        config.data.folder_labels, config.data.image_extensions,
    )
    frame = frame.drop(columns=["preprocessed_path", *CORNEA_BOX_COLUMNS], errors="ignore")
    labels = config.data.labels
    frame, duplicates = deduplicate_images(frame, labels)
    source = "raw"
    cache = config.data.preprocessed_images_csv
    if config.data.medsam:
        source = "medsam"
    elif config.data.cornea_boxes_csv is not None:
        source = "cornea_boxes"
        frame = attach_cornea_boxes(frame, config.data.cornea_boxes_csv, config.data.data_root)
    elif cache is not None:
        source = "preprocessed"
        frame = attach_preprocessed_images(frame, cache, config.data.data_root)
    if config.trainer.test_size is None:
        frame = assign_folds(frame, labels, config.trainer.folds, config.trainer.seed)
    else:
        frame = assign_train_test(frame, labels, config.trainer.test_size, config.trainer.seed)
    config.trainer.output_dir = create_sweep_directory(config.trainer.output_dir)
    output = config.trainer.output_dir
    print(f"Sweep output: {config.trainer.output_dir.resolve()}")
    print(f"Image source: {source}")
    if duplicates:
        pd.DataFrame(duplicates).to_csv(output / "duplicate_images.csv", index=False)
        print(f"Excluded {len(duplicates)} pixel-identical image copies")
    if source == "medsam":
        preprocessed = generate_preprocessed_images(frame, config.trainer.output_dir)
        frame = attach_preprocessed_images(frame, preprocessed, config.data.data_root)
    config.save(config.trainer.output_dir / "config.yml")
    manifest = frame.copy()
    manifest["image_path"] = manifest["image_path"].map(
        lambda p: str(Path(p).relative_to(config.data.data_root.resolve()))
        if Path(p).is_relative_to(config.data.data_root.resolve()) else p
    )
    if source == "medsam":
        manifest["preprocessed_path"] = manifest["preprocessed_path"].map(
            lambda path: str(Path(path).relative_to(config.trainer.output_dir.resolve()))
        )
    manifest.to_csv(config.trainer.output_dir / "manifest.csv", index=False)
    with tempfile.TemporaryDirectory(prefix="resize_cache_", dir=output) as cache_directory:
        resized_images = None
        if config.trainer.cache_resized_images:
            resized_images = Path(cache_directory) / "images.npy"
            cache_resized_images(frame, config.transforms, labels, resized_images)
        results = [
            result
            for backbone in config.model.backbones
            for freeze in config.model.freeze_backbone
            for result in run_backbone(config, frame, backbone, freeze, resized_images=resized_images)
        ]
    write_sweep_report(config, frame, results)
    if config.trainer.embeddings:
        from cornea.benchmark.embedding_analysis import project_embeddings

        for backbone in config.model.backbones:
            for freeze in config.model.freeze_backbone:
                mode = MODE_NAMES[freeze].lower()
                project_embeddings(output, backbone, mode, plot_root=output / "plots" / "embeddings")
    print(f"Sweep complete: {output.resolve()}")
    return output


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path)
    main(parser.parse_args().config)
