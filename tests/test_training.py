import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cornea.config import load_config
from cornea.modeling.classifier import BACKBONES, CorneaClassifier, create_backbone
from cornea.preprocessing.cohort import (
    assign_folds,
    assign_train_test,
    deduplicate_images,
)
from cornea.preprocessing.dataset import (
    CorneaDataset,
    cache_resized_images,
    make_transforms,
)
from cornea.training.metrics import classification_metrics
from cornea.training.trainer import Trainer, TrainerConfig
from scripts.run import create_sweep_directory, main

DEFAULTS = load_config()
LABELS = DEFAULTS.data.labels
FOLDER_LABELS = DEFAULTS.data.folder_labels


class TrainingTests(unittest.TestCase):
    def test_patient_folds(self):
        rows = [
            {"patient_id": f"patient_{patient}", **dict(zip(LABELS, targets, strict=True))}
            for patient in range(10)
            for targets in FOLDER_LABELS.values()
        ]
        frame = assign_folds(pd.DataFrame(rows), LABELS)
        self.assertEqual(frame.groupby("patient_id")["fold"].nunique().max(), 1)
        self.assertEqual(set(frame["fold"]), set(range(5)))
        self.assertTrue(frame[LABELS].eq([1, 1, 0]).all(axis=1).any())

    def test_metrics(self):
        targets = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
        probabilities = np.array([[.9, .9, .1], [.1, .1, .9], [.9, .1, .1], [.1, .1, .1]])
        metrics, _ = classification_metrics(targets, probabilities, LABELS)
        np.testing.assert_allclose(metrics.sensitivity, [.5, 1, np.nan], equal_nan=True)
        np.testing.assert_allclose(metrics.specificity, [.5, 1, .75])

    def test_patient_train_test_split(self):
        frame = pd.DataFrame([
            {"patient_id": f"patient_{patient}", **dict(zip(LABELS, targets, strict=True))}
            for patient in range(10)
            for targets in FOLDER_LABELS.values()
        ])
        assigned = assign_train_test(frame, LABELS, .2, 42)
        pd.testing.assert_frame_equal(assigned, assign_train_test(frame, LABELS, .2, 42))
        self.assertEqual(assigned.groupby("patient_id")["split"].nunique().max(), 1)
        self.assertEqual(assigned.groupby("split").size().to_dict(), {"train": 32, "test": 8})
        self.assertTrue(assigned["split"].eq("test").equals(assigned["fold"].eq(0)))

    def test_binary_metrics_use_the_positive_class(self):
        targets = np.array([[0], [0], [1], [1]])
        scores = np.array([[.1], [.2], [.9], [.1]])
        metrics, matrices = classification_metrics(targets, scores, ["fungal"])
        self.assertEqual(metrics.loc[0, "sensitivity"], .5)
        self.assertEqual(metrics.loc[0, "specificity"], 1)
        np.testing.assert_array_equal(matrices, [[[2, 0], [1, 1]]])

    def test_resize_cache_preserves_masks_augmentation_and_fold_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index in range(3):
                path = root / f"{index}.png"
                pixels = np.roll(np.arange(15 * 19 * 3, dtype=np.uint8).reshape(15, 19, 3), index, axis=1)
                Image.fromarray(pixels).save(path)
                rows.append({"image_path": str(path), "fungal": index % 2,
                             "cornea_left": 2 + index, "cornea_top": 2, "cornea_right": 16, "cornea_bottom": 13})
            frame = pd.DataFrame(rows)
            config = load_config().transforms
            config.image_size = 12
            transform = make_transforms(config, training=True)
            cache = root / "resized.npy"
            cache_resized_images(frame, config, ["fungal"], cache)
            subset = frame.iloc[[2, 0]]
            disk = CorneaDataset(subset, transform, ["fungal"])
            resized = CorneaDataset(subset, transform, ["fungal"], resized_images=cache)
            for seed in (7, 42):
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    expected = tuple(disk[index] for index in range(len(disk)))
                    torch.random.default_generator.manual_seed(seed)
                    actual = tuple(resized[index] for index in range(len(resized)))
                for original, cached in zip(expected, actual, strict=True):
                    for left, right in zip(original, cached, strict=True):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_exact_image_duplicates_link_patient_groups_before_splitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for filename, patient_id, color in (
                ("a.png", "alpha", 15), ("b.bmp", "bravo", 15),
                ("c.png", "bravo", 35), ("d.png", "charlie", 35),
                ("e.png", "charlie", 45), ("f.png", "delta", 55),
            ):
                path = root / filename
                Image.new("RGB", (4, 4), (color, 0, 0)).save(path)
                rows.append({"image_path": str(path), "patient_id": patient_id, "fungal": 1})
            cohort = pd.DataFrame(rows)
            retained, copies = deduplicate_images(cohort, ["fungal"])
            self.assertEqual(len(copies), 2)
            self.assertEqual(len(retained), 4)
            self.assertTrue(retained["image_sha256"].is_unique)
            self.assertEqual(retained["patient_id"].tolist(), ["alpha", "alpha", "alpha", "delta"])
            folds = assign_folds(retained, ["fungal"], n_splits=2)
            self.assertEqual(folds.loc[folds["patient_id"].eq("alpha"), "fold"].nunique(), 1)
            cohort.loc[1, "fungal"] = 0
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                deduplicate_images(cohort, ["fungal"])

    def test_resnet_backbone(self):
        torch.set_num_threads(2)
        model = CorneaClassifier(pretrained=False, freeze_backbone=True).train()
        self.assertEqual(len(model.backbone.layer3), 6)
        self.assertFalse(model.backbone.training)
        logits = model(torch.randn(2, 3, 32, 32))
        nn.BCEWithLogitsLoss()(logits, torch.ones(2, 3)).backward()
        self.assertIsNotNone(model.classifier.weight.grad)
        self.assertIsNone(model.backbone.conv1.weight.grad)

    def test_training_and_evaluation(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label_index, folder in enumerate(FOLDER_LABELS):
                (root / folder).mkdir()
                for patient_index, patient in enumerate(["alpha", "bravo", "charlie", "delta"]):
                    color = (48 + 32 * label_index, 48 + 32 * patient_index, 120)
                    Image.new("RGB", (40, 40), color).save(root / folder / f"{patient} 2024.jpg")
            cached_image = root / "cached.png"
            Image.new("RGB", (40, 40), (120, 100, 80)).save(cached_image)
            cache_manifest = root / "cached_images.csv"
            pd.DataFrame([
                {"source": str(path.relative_to(root)), "preprocessed_path": cached_image.name}
                for path in root.rglob("*.jpg")
            ]).to_csv(cache_manifest, index=False)
            def tiny_model(**kwargs):
                backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 16))
                with patch("cornea.modeling.classifier.create_backbone", return_value=(backbone, 16)):
                    return CorneaClassifier(**kwargs)

            config = load_config()
            config.data.data_root = root
            config.data.preprocessed_images_csv = None
            config.model.backbones = ["resnet18", "swin_t"]
            config.model.freeze_backbone = [False, True]
            config.model.pretrained = False
            config.trainer.output_dir = root / "outputs"
            config.trainer.folds = 2
            config.trainer.epochs = 1
            config.trainer.batch_size = 4
            config.trainer.threshold = 0.7
            config.trainer.weight_decay = 0.02
            config.transforms.image_size = 32
            config_path = root / "experiment.yml"
            config.save(config_path)
            with patch("cornea.config.DEFAULT_CONFIG", config_path), patch("matplotlib.pyplot.show"):
                with patch("cornea.training.cross_validation.CorneaClassifier", side_effect=tiny_model) as factory:
                    output = main()
                config.data.preprocessed_images_csv = cache_manifest
                config.save(config_path)
                with patch("cornea.training.cross_validation.CorneaClassifier", side_effect=tiny_model):
                    cached_output = main()
            raw_inputs = pd.read_csv(output / "manifest.csv")
            cached_inputs = pd.read_csv(cached_output / "manifest.csv")
            self.assertTrue(cached_inputs["preprocessed_path"].eq(str(cached_image)).all())
            pd.testing.assert_frame_equal(raw_inputs, cached_inputs.drop(columns="preprocessed_path"))
            self.assertTrue(output.name.startswith("sweep_"))
            self.assertEqual(output.parent, root / "outputs")
            for name in ("experiment_comparison.png",
                         "confusion_matrices_frozen.png", "confusion_matrices_unfrozen.png"):
                self.assertTrue((output / "plots" / name).is_file(), name)
                with Image.open(output / "plots" / name) as image:
                    image.verify()
            pooled = pd.read_csv(output / "out_of_fold_predictions.csv")
            self.assertEqual(len(pooled), 64)
            pooled_metrics = pd.read_csv(output / "pooled_metrics.csv")
            self.assertEqual(pooled_metrics["images"].tolist(), [16] * 4)
            self.assertEqual(pooled_metrics["majority_baseline_accuracy"].tolist(), [.25] * 4)
            combinations = list(product(config.model.backbones, config.model.freeze_backbone))
            self.assertEqual(
                [(call.kwargs["backbone"], call.kwargs["freeze_backbone"])
                 for call in factory.call_args_list],
                [combination for combination in combinations for _ in range(2)],
            )
            for backbone, freeze in combinations:
                mode = "frozen" if freeze else "unfrozen"
                run_dir = output / "folds" / backbone / mode
                self.assertEqual({path.name for path in run_dir.iterdir()}, {"fold_1", "fold_2"})
                for fold in [1, 2]:
                    fold_dir = run_dir / f"fold_{fold}"
                    self.assertEqual({path.name for path in fold_dir.iterdir()},
                                     {"final.pt", "history.csv", "validation_metrics.csv"})
                    self.assertTrue((output / "plots" / "training" / backbone / mode / f"fold_{fold}.png").is_file())
                    saved = torch.load(fold_dir / "final.pt", weights_only=True)
                    self.assertEqual(saved["labels"], LABELS)
                    self.assertEqual(saved["backbone"], backbone)
                    self.assertEqual(saved["freeze_backbone"], freeze)
                    self.assertEqual(saved["threshold"], 0.7)
                    self.assertEqual("model_state_dict" in saved, not freeze)
                    if freeze:
                        self.assertTrue((fold_dir / saved["backbone_path"]).is_file())
                predictions = pooled[(pooled.backbone == backbone) & (pooled.freeze_backbone == freeze)]
                self.assertEqual(predictions["image_path"].nunique(), 16)
                self.assertEqual(len(predictions), 16)
            self.assertFalse(list((output / "plots").rglob("*.csv")))
            self.assertEqual({path.suffix for path in (output / "plots").rglob("*") if path.is_file()}, {".png"})
            combined = pd.read_csv(output / "fold_metrics.csv")
            self.assertEqual(len(combined), 24)
            self.assertEqual(set(zip(combined.backbone, combined.freeze_backbone, strict=True)), set(combinations))
            summary = pd.read_csv(output / "summary.csv")
            self.assertEqual(set(zip(summary.backbone, summary.freeze_backbone, strict=True)), set(combinations))
            for stat in ("mean", "std"):
                expected = combined.groupby(["backbone", "freeze_backbone", "label"]).specificity.agg(stat)
                actual = summary.set_index(expected.index.names)[f"specificity_{stat}"]
                pd.testing.assert_series_equal(actual, expected, check_names=False)
            for fold in [1, 2]:
                paths = [group.image_path.tolist() for _, group in
                         pooled.loc[pooled.fold == fold].groupby(["backbone", "freeze_backbone"])]
                self.assertTrue(all(part == paths[0] for part in paths))
            saved_config = load_config(output / "config.yml")
            self.assertEqual(saved_config.model.backbones, config.model.backbones)
            self.assertEqual(saved_config.model.freeze_backbone, [False, True])
            self.assertEqual(saved_config.trainer.output_dir, output)

    def test_unique_sweep_directories(self):
        with tempfile.TemporaryDirectory() as directory, patch("scripts.run.datetime") as clock:
            clock.now.return_value.strftime.return_value = "20261110_120000"
            first = create_sweep_directory(Path(directory) / "outputs")
            marker = first / "existing.txt"
            marker.write_text("keep")
            second = create_sweep_directory(Path(directory) / "outputs")
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir() and second.is_dir())
            self.assertEqual(marker.read_text(), "keep")

    def test_backbone_factory(self):
        torch.set_num_threads(2)
        for name in BACKBONES:
            with self.subTest(backbone=name):
                model = CorneaClassifier(backbone=name, pretrained=False, freeze_backbone=True).train()
                self.assertFalse(model.backbone.training)
                parameter_count = sum(p.numel() for p in model.backbone.parameters())
                self.assertGreater(parameter_count, 10_000_000)
                self.assertLess(parameter_count, 50_000_000)
                image_size = 224 if name == "maxvit_t" else 64
                logits = model(torch.randn(2, 3, image_size, image_size))
                self.assertEqual(logits.shape, (2, 3))
                logits.sum().backward()
                self.assertIsNotNone(model.classifier.weight.grad)
                self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                del model
        with self.assertRaisesRegex(ValueError, "Unknown backbone"):
            create_backbone("missing", pretrained=False)

    def test_parameter_budget_boundaries(self):
        for count in (10_000_000, 50_000_000):
            with self.subTest(parameters=count):
                backbone = nn.Module()
                backbone.features = nn.Parameter(torch.empty(count, device="meta"))
                backbone.fc = nn.Linear(1, 1, device="meta")
                with patch("cornea.modeling.classifier.models.get_model", return_value=backbone):
                    with self.assertRaisesRegex(ValueError, "strictly more than 10M and fewer than 50M"):
                        create_backbone("resnet18", pretrained=False)

    def test_config_round_trip_and_legacy_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            config = load_config()
            config.trainer.epochs = 2
            config.model.freeze_backbone = [False]
            config.save(path)
            self.assertEqual(load_config(path), config)

            values = yaml.safe_load(path.read_text())
            self.assertEqual(set(values), {"model", "trainer", "data", "transforms"})
            for key in ("folds", "batch_size", "num_workers"):
                values["data"][key] = values["trainer"].pop(key)
            transforms = values.pop("transforms")
            values["data"].update(transforms.pop("augment"))
            values["data"].update(transforms)
            values["data"]["image_source"] = "preprocessed"
            values["model"]["freeze_backbone"] = False
            path.write_text(yaml.safe_dump(values))
            self.assertEqual(load_config(path), config)

    def test_precision_cpu_fallback(self):
        for precision in ("fp16", "bf16", "fp32"):
            with (self.subTest(precision=precision), tempfile.TemporaryDirectory() as directory,
                  patch("torch.cuda.is_available", return_value=False)):
                model = nn.Linear(4, 3)
                loader = DataLoader(TensorDataset(torch.randn(4, 4), torch.ones(4, 3)), batch_size=2)
                trainer = Trainer(model, TrainerConfig(output_dir=Path(directory), precision=precision), loader, loader)
                before = model.weight.detach().clone()
                loss = trainer._run_epoch(loader, training=True)
                self.assertTrue(np.isfinite(loss))
                self.assertFalse(torch.equal(before, model.weight))
                self.assertEqual(trainer.precision, "fp32")
                self.assertFalse(trainer.amp_enabled)
                self.assertFalse(trainer.scaler.is_enabled())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_mixed_precision_training(self):
        precisions = ["fp16"]
        if torch.cuda.is_bf16_supported():
            precisions.append("bf16")
        for precision in precisions:
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
                model = nn.Linear(4, 3)
                loader = DataLoader(TensorDataset(torch.randn(4, 4), torch.ones(4, 3)), batch_size=2)
                trainer = Trainer(model, TrainerConfig(output_dir=Path(directory), precision=precision), loader, loader)
                dtypes = []
                hook = model.register_forward_hook(
                    lambda _module, _args, output, dtypes=dtypes: dtypes.append(output.dtype)
                )
                try:
                    before = model.weight.detach().clone()
                    loss = trainer._run_epoch(loader, training=True)
                    self.assertEqual(set(dtypes), {torch.float16 if precision == "fp16" else torch.bfloat16})
                    dtypes.clear()
                    val_loss, _, probabilities = trainer._run_epoch(loader)
                finally:
                    hook.remove()
                self.assertTrue(np.isfinite(loss) and np.isfinite(val_loss))
                self.assertTrue(np.isfinite(probabilities).all())
                self.assertFalse(torch.equal(before, model.weight))
                self.assertEqual(set(dtypes), {torch.float32})
                self.assertEqual(model.weight.dtype, torch.float32)
                self.assertEqual(trainer.scaler.is_enabled(), precision == "fp16")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_compiled_training_keeps_short_batch_validation_and_checkpoints_eager(self):
        with tempfile.TemporaryDirectory() as directory, patch("cornea.training.trainer.torch.compile") as compile_model:
            model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3))
            loader = DataLoader(TensorDataset(torch.rand(3, 3, 8, 8), torch.ones(3, 3)), batch_size=2)
            compiled_batches = []

            def compiled_forward(batch):
                compiled_batches.append((len(batch), batch.is_contiguous(memory_format=torch.channels_last)))
                return model(batch)

            compile_model.return_value = compiled_forward
            config = TrainerConfig(output_dir=Path(directory), compile_model=True, channels_last=True,
                                   fused_adamw=True, precision="fp16")
            trainer = Trainer(model, config, loader, loader)
            trainer._run_epoch(loader, training=True)
            _, _, probabilities = trainer._run_epoch(loader)
            trainer.checkpoints.save({})
            saved = torch.load(trainer.checkpoint_path, weights_only=True)
            self.assertEqual(saved["model_state_dict"].keys(), model.state_dict().keys())
            compile_model.assert_called_once_with(model, dynamic=False)
            self.assertEqual(compiled_batches, [(2, True)])
            self.assertEqual(probabilities.shape, (3, 3))

    def test_validation_schedule_and_checkpoint(self):
        for epochs, interval, selection, expected in (
            (50, 5, "best", list(range(5, 51, 5))),
            (12, 5, "best", [5, 10, 12]),
            (3, 5, "best", [3]),
            (3, 1, "best", [1, 2, 3]),
            (3, 1, "final", [3]),
        ):
            with self.subTest(epochs=epochs, interval=interval, selection=selection), tempfile.TemporaryDirectory() as directory:
                model = nn.Linear(1, 1)
                frame = pd.DataFrame({
                    "image_path": ["a.png", "b.png", "c.png", "d.png"],
                    "fungal": [1, 0, 0, 1],
                    "bacterial": [1, 0, 0, 1],
                })
                loader = SimpleNamespace(dataset=SimpleNamespace(label_col=["fungal", "bacterial"], frame=frame))
                trainer = Trainer(model, TrainerConfig(
                    epochs=epochs, validation_interval=interval, output_dir=Path(directory),
                    checkpoint_selection=selection,
                ), loader, loader)
                current_epoch = 0
                validated_epochs = []

                def run_epoch(
                    loader, training=False, description="Val", *, model=model, validated_epochs=validated_epochs,
                ):
                    nonlocal current_epoch
                    if training:
                        current_epoch += 1
                        with torch.no_grad():
                            model.weight.fill_(current_epoch)
                        return 0.5
                    validated_epochs.append(current_epoch)
                    loss = 0.1 if len(validated_epochs) == 2 else 0.5
                    probabilities = (
                        [[0.9], [0.8], [0.2], [0.1]] if len(validated_epochs) == 1 else
                        [[0.9], [0.2], [0.1], [0.8]] if len(validated_epochs) == 2 else
                        [[0.9], [0.8], [0.7], [0.1]]
                    )
                    return (loss, np.repeat([[1], [0], [0], [1]], 2, axis=1),
                            np.repeat(probabilities, 2, axis=1))

                plots = []

                def capture_plot(plots=plots):
                    ax = plt.gcf().axes[0]
                    plots.append((ax.get_ylabel(), {
                        line.get_label(): (list(line.get_xdata()), list(line.get_ydata()))
                        for line in ax.get_lines()
                    }))

                with (patch.object(trainer, "_run_epoch", side_effect=run_epoch),
                      patch("cornea.training.trainer.tqdm.write"),
                      patch("matplotlib.pyplot.show", side_effect=capture_plot)):
                    selected_metrics, predictions = trainer.train()
                self.assertEqual(current_epoch, epochs)
                self.assertEqual(validated_epochs, expected)
                history = pd.read_csv(Path(directory) / "history.csv")
                self.assertEqual(len(history), epochs)
                self.assertEqual(history.loc[history.val_loss.notna(), "epoch"].tolist(), expected)
                metrics = pd.read_csv(Path(directory) / "validation_metrics.csv")
                self.assertEqual(metrics.epoch.tolist(), [epoch for epoch in expected for _ in range(2)])
                expected_specificity = ([0.5, 1.0] + [0.0] * len(expected))[:len(expected)]
                np.testing.assert_allclose(metrics.specificity, np.repeat(expected_specificity, 2))
                for name in ("precision", "sensitivity", "specificity", "f1", "auroc", "average_precision"):
                    self.assertIn(name, metrics.columns)
                    np.testing.assert_allclose(
                        history.loc[history.val_loss.notna(), f"val_macro_{name}"],
                        metrics.groupby("epoch")[name].mean(),
                    )
                    self.assertTrue(history.loc[history.val_loss.isna(), f"val_macro_{name}"].isna().all())
                self.assertEqual(plots[0][0], "Specificity")
                self.assertEqual(plots[0][1]["fungal"][0], expected)
                np.testing.assert_allclose(plots[0][1]["fungal"][1], expected_specificity)
                np.testing.assert_allclose(plots[0][1]["Macro average"][1], expected_specificity)
                with Image.open(Path(directory) / "specificity.png") as image:
                    image.verify()
                saved = torch.load(trainer.checkpoint_path, weights_only=True)
                selected_epoch = expected[1] if len(expected) > 1 else expected[0]
                self.assertEqual(trainer.checkpoint_path.name, f"{selection}.pt")
                self.assertEqual(saved["epoch"], selected_epoch)
                self.assertEqual(saved["model_state_dict"]["weight"].item(), selected_epoch)
                pd.testing.assert_frame_equal(
                    selected_metrics, metrics.loc[metrics.epoch.eq(selected_epoch), selected_metrics.columns]
                    .reset_index(drop=True),
                )
                expected_scores = [0.9, 0.2, 0.1, 0.8] if len(expected) > 1 else [0.9, 0.8, 0.2, 0.1]
                pd.testing.assert_frame_equal(predictions[frame.columns], frame)
                for label in loader.dataset.label_col:
                    self.assertEqual(predictions[f"{label}_probability"].tolist(), expected_scores)
                    self.assertEqual(predictions[f"{label}_prediction"].tolist(),
                                     [int(score >= saved["threshold"]) for score in expected_scores])




if __name__ == "__main__":
    unittest.main()
