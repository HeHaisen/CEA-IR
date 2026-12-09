from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def images(root: Path, recursive=False):
    paths = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in paths if p.is_file() and p.suffix.lower() in EXTENSIONS)


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def center_crop_16(image):
    height, width = image.shape[:2]
    if min(height, width) < 16:
        raise ValueError("Center crop requires at least 16 pixels on each side")
    dy, dx = height % 16, width % 16
    top, left = dy // 2, dx // 2
    return image[top:top + height - dy, left:left + width - dx]


def to_tensor(image):
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)
