"""Deterministic image views shared by experiment, explanations, and demo."""
from functools import lru_cache
import hashlib
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from data.download_data import CLASSES, ROOT

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CONDITIONS = ("clean", "pattern", "shadow_jpeg")


@lru_cache(maxsize=8)
def grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.linspace(-1, 1, size, dtype=np.float32)
    return np.meshgrid(coordinates, coordinates)


def base_image(image: Image.Image, size: int) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def to_tensor(image: Image.Image) -> torch.Tensor:
    values = np.asarray(image, dtype=np.float32) / 255
    normalized = (values - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy())


def alter(image: Image.Image, file_id: str, condition: str) -> Image.Image:
    if condition == "clean":
        return image
    if condition == "flip":
        return ImageOps.mirror(image)
    if condition.startswith("train_"):
        image = ImageOps.mirror(image)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{condition}:{file_id}".encode()).digest()[:8], "big"))
    rgb = np.asarray(image, dtype=np.float32) / 255
    x, y = grid(image.width)
    theta = rng.uniform(0, 2 * np.pi)
    u = x * np.cos(theta) + y * np.sin(theta)

    if condition == "shadow_jpeg":
        shadow = 1 - 0.62 / (1 + np.exp(-12 * (u - rng.uniform(-0.25, 0.25))))
        changed = np.clip(rgb * shadow[..., None], 0, 1)
        buffer = BytesIO()
        Image.fromarray(np.uint8(255 * changed + 0.5)).save(buffer, format="JPEG", quality=24)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")

    if condition == "pattern":
        v = y * np.cos(theta) - x * np.sin(theta)
        texture = np.sign(np.sin(16 * u) * np.sin(17 * v))
        color = rng.uniform(0.24, 0.80, 3)
        replacement = color + 0.19 * texture[..., None]
    elif condition.startswith("train_"):
        color = rng.uniform(0.28, 0.95, 3)
        shade = 0.14 * u + 0.09 * np.sin(rng.uniform(1.1, 3.2) * u + rng.uniform(-np.pi, np.pi))
        replacement = color + shade[..., None]
    else:
        raise ValueError(f"Unknown image view {condition}")

    neutral = np.clip(1 - (rgb.max(axis=2) - rgb.min(axis=2)) / 0.17, 0, 1)
    brightness = np.clip((rgb.min(axis=2) - 0.52) / 0.35, 0, 1)
    edge_prior = 0.28 + 0.72 * np.clip((np.hypot(x, y) - 0.14) / 0.86, 0, 1)
    weight = (0.92 * neutral * brightness * edge_prior)[..., None]
    changed = (1 - weight) * rgb + weight * replacement
    return Image.fromarray(np.uint8(255 * np.clip(changed, 0, 1) + 0.5))


def open_view(file_id: str, size: int, condition: str = "clean") -> Image.Image:
    with Image.open(ROOT / file_id) as source:
        return alter(base_image(source, size), file_id, condition)


class Views(Dataset):
    def __init__(self, rows: list[dict], size: int, conditions: tuple[str, ...]):
        self.rows = rows
        self.size = size
        self.conditions = conditions

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(ROOT / row["file"]) as source:
            image = base_image(source, self.size)
        views = [to_tensor(alter(image, row["file"], condition)) for condition in self.conditions]
        return torch.stack(views), CLASSES.index(row["label"])
