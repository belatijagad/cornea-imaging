import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .image_preparation import CORNEA_BOX_COLUMNS


class CorneaDataset(Dataset):
    def __init__(self, frame, transform, label_col, *, resized_images=None):
        self.label_col = label_col
        self.frame = frame.reset_index(drop=True)
        self.resized_images = resized_images
        self._images = None
        self.cache_rows = frame.index.to_numpy() if resized_images is not None else None
        self.transform = transforms.Compose(transform.transforms[1:]) if resized_images is not None else transform
        self.targets = torch.as_tensor(self.frame[label_col].to_numpy(dtype=np.float32))
        self.input_column = "preprocessed_path" if "preprocessed_path" in self.frame else "image_path"
        self.cornea_boxes = (
            self.frame[CORNEA_BOX_COLUMNS].to_numpy(dtype=np.float64)
            if self.input_column == "image_path" and all(column in self.frame for column in CORNEA_BOX_COLUMNS)
            else None
        )

    def __len__(self):
        return len(self.frame)

    def __getstate__(self):
        return {**self.__dict__, "_images": None}

    def __getitem__(self, idx):
        if self.resized_images is not None:
            if self._images is None:
                self._images = np.load(self.resized_images, mmap_mode="r", allow_pickle=False)
            image = Image.fromarray(self._images[self.cache_rows[idx]])
            return self.transform(image), self.targets[idx].clone()
        row = self.frame.iloc[idx]
        with Image.open(row[self.input_column]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        if self.cornea_boxes is not None:
            box = tuple(self.cornea_boxes[idx])
            left, top, right, bottom = box
            width, height = image.size
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError(f"Cornea box {box} must be an ordered rectangle within image size {image.size}")
            mask = Image.new("L", image.size)
            ImageDraw.Draw(mask).ellipse(box, fill=255)
            image = Image.composite(image, Image.new("RGB", image.size), mask)
        return self.transform(image), self.targets[idx].clone()


def make_transforms(config, training=False):
    operations = [transforms.Resize((config.image_size, config.image_size))]
    if training:
        operations += [transforms.RandomHorizontalFlip(config.augment.horizontal_flip_probability),
                       transforms.RandomRotation(config.augment.rotation_degrees)]
    return transforms.Compose(operations + [transforms.ToTensor(), transforms.Normalize(config.mean, config.std)])


def cache_resized_images(frame, config, labels, path):
    size = config.image_size
    resize = make_transforms(config).transforms[0]
    dataset = CorneaDataset(frame, resize, labels)
    images = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(frame), size, size, 3))
    for index in range(len(frame)):
        image, _ = dataset[index]
        images[index] = np.asarray(image)
    images.flush()
