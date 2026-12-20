"""GTSRB splits and image preprocessing shared by the report experiments."""

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import GTSRB
from torchvision.transforms import RandomCrop, Resize, ToTensor

TARGET = 0
RESIZE = Resize((32, 32))
TENSOR = ToTensor()
EDGE_POINTS = ((4, 1), (15, 2), (27, 1), (1, 9), (30, 10), (2, 21),
               (30, 23), (5, 30), (16, 29), (27, 30))


def split_samples(data_root):
    """Recreate the report's per-class Seed 0 split of the 26,640-image archive."""
    source = Path(data_root) / "gtsrb" / "GTSRB" / "Training"
    manifest = json.loads(Path(__file__).with_name("split_seed0.json").read_text())
    training, validation = [], []
    for name, split in sorted(manifest.items()):
        label = int(name)
        training.extend((source / name / file, label) for file in split["train"])
        validation.extend((source / name / file, label) for file in split["val"])
    if not source.is_dir():
        raise FileNotFoundError(f"Missing GTSRB training archive at {source}")
    if (len(training), len(validation)) != (23976, 2664):
        raise ValueError("Expected 23,976 training and 2,664 validation samples from the report archive")
    return training, validation


def calibration_samples(training):
    samples = list(training)
    random.Random(42).shuffle(samples)
    return samples[:500]


class Images(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return image.convert("RGB"), label


def official_test(data_root):
    return GTSRB(str(data_root), split="test", download=False)


def mark(image, trigger):
    pixels = np.array(image)
    if trigger == "white":
        pixels[-3:, -3:] = 255
    elif trigger == "edge":
        for x, y in EDGE_POINTS:
            pixels[y, x] = np.rint(pixels[y, x] * 0.92 + 255 * 0.08).astype(np.uint8)
    else:
        raise ValueError(f"Unknown trigger {trigger}")
    return Image.fromarray(pixels)


def jpeg(image, quality):
    if quality == 0:
        return image
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


class CalibrationImages(Images):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return TENSOR(RESIZE(image)), label


class TrainingImages(Dataset):
    def __init__(self, samples, kind, seed):
        self.images = Images(samples)
        self.kind = kind
        self.crop = RandomCrop((32, 32), padding=4)
        self.marked = set()
        if kind != "clean":
            indices = np.random.RandomState(seed).choice(
                len(samples), round(0.1 * len(samples)), replace=False
            )
            self.marked = set(indices.tolist())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, label = self.images[index]
        image = RESIZE(image)
        if index in self.marked:
            image = mark(image, "white" if self.kind == "white" else "edge")
            label = TARGET
        if self.kind == "adaptive" and random.random() < 0.5:
            image = jpeg(image, random.randint(50, 95))
        return TENSOR(self.crop(image)), label


class PairedImages(Dataset):
    def __init__(self, images, trigger, quality=0):
        self.images = images
        self.trigger = trigger
        self.quality = quality

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, label = self.images[index]
        image = RESIZE(image)
        marked = mark(image, self.trigger)
        return TENSOR(jpeg(image, self.quality)), TENSOR(jpeg(marked, self.quality)), label
