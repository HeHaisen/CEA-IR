"""Restore an RGB image with a locally trained checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from .checkpoints import load_weights
from .data.images import read_rgb, to_tensor
from .models import CEAIR


def add_model_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scale", choices=("small", "base"), default="small")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def load_model(args):
    model = CEAIR(args.scale)
    load_weights(model, args.checkpoint)
    return model.to(args.device).eval()


@torch.inference_mode()
def restore(model, batch):
    height, width = batch.shape[-2:]
    bottom, right = (-height) % 8, (-width) % 8
    if bottom or right:
        mode = "reflect" if bottom < height and right < width else "replicate"
        batch = F.pad(batch, (0, right, 0, bottom), mode=mode)
    return model(batch)[..., :height, :width].clamp(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path")
    image = to_tensor(read_rgb(args.input))[None].to(args.device)
    restored = restore(load_model(args), image)[0].permute(1, 2, 0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(restored.mul(255).round().byte().cpu().numpy()).save(args.output)


if __name__ == "__main__":
    main()
