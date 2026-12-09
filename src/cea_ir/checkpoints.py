"""Load restoration weights and atomically save a training snapshot."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def load_weights(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = payload.get("model", payload)
    model.load_state_dict(weights, strict=True)


def save_snapshot(payload, path: Path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
