import random

import numpy as np
from torch.utils.data import Dataset

from .benchmarks import benchmark_samples
from .images import center_crop_16, read_rgb, to_tensor


def train_patch(arrays, size):
    height, width = arrays[0].shape[:2]
    # Center-crop to a multiple of 16 before extracting paired patches.
    if min(height, width) >= 16:
        arrays = [center_crop_16(a) for a in arrays]
        height, width = arrays[0].shape[:2]
    padding = ((0, max(0, size-height)), (0, max(0, size-width)), (0, 0))
    y = random.randint(0, max(0, height-size))
    x = random.randint(0, max(0, width-size))
    mode = random.randint(1, 7)
    result = []
    for a in arrays:
        patch = np.pad(a, padding, mode="reflect")[y:y+size, x:x+size]
        patch = np.rot90(patch, k=mode // 2)
        result.append(np.flipud(patch) if mode % 2 else patch)
    return result


class RestorationDataset(Dataset):
    def __init__(self, name, root, split, patch_size=128):
        self.samples = benchmark_samples(name, root, split)
        if not self.samples:
            raise ValueError(f"No {split} images in {root}")
        self.name = name
        self.training = split == "train"
        self.patch_size = patch_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        clean = read_rgb(item.target)
        arrays = [clean] if item.input is None else [clean, read_rgb(item.input)]
        if len(arrays) == 2 and arrays[0].shape != arrays[1].shape:
            if not self.training or self.name == "paired":
                raise ValueError(f"Misaligned pair: {item.input}, {item.target}")
            # Use the common image extent for benchmark training pairs.
            height = min(a.shape[0] for a in arrays)
            width = min(a.shape[1] for a in arrays)
            arrays = [a[:height, :width] for a in arrays]
        if self.training:
            arrays = train_patch(arrays, self.patch_size)
        clean = arrays[0]
        if item.input is None:
            noisy = clean.astype(np.float32) + np.random.randn(*clean.shape) * item.sigma
            degraded = np.clip(noisy, 0, 255).astype(np.uint8)
        else:
            degraded = arrays[1]
        return to_tensor(degraded), to_tensor(clean), item.task
