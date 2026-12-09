from dataclasses import dataclass
from pathlib import Path
import math
import tomllib


@dataclass(frozen=True)
class Recipe:
    dataset: str
    epochs: int
    scale: str = "small"
    global_batch: int = 64
    lr: float = 0.0005
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    fft_mode: str = "complex"
    fft_weight: float = 0.1
    crop: int = 128
    final_crop: int = 192
    seed: int = 42

    def __post_init__(self):
        for field, options in {
            "dataset": ("aio3", "aio5", "cdd11", "paired"),
            "scale": ("small", "base"),
            "fft_mode": ("complex",),
            "optimizer": ("adamw",),
        }.items():
            if getattr(self, field) not in options:
                raise ValueError(f"{field} must be one of {options}")
        for field in ("epochs", "global_batch", "crop", "final_crop"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.crop % 8 or self.final_crop % 8:
            raise ValueError("Crop sizes must be divisible by 8")
        for field in ("lr", "weight_decay", "fft_weight"):
            value = getattr(self, field)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be a finite nonnegative number")
        if self.lr == 0:
            raise ValueError("lr must be positive")


def load_recipe(path: Path, **overrides):
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Recipe(**values)
