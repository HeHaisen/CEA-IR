"""Evaluate RGB restoration, reporting per-task means and the task macro-average."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .data.dataset import RestorationDataset
from .inference import add_model_args, load_model, restore


def scores(clean, restored):
    reference, prediction = [img.permute(1, 2, 0).cpu().numpy() for img in (clean, restored)]
    return (peak_signal_noise_ratio(reference, prediction, data_range=1.0),
            structural_similarity(reference, prediction, channel_axis=2, data_range=1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--dataset", choices=("aio3", "aio5", "cdd11", "paired"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    dataset = RestorationDataset(args.dataset, args.data, "test")
    model = load_model(args)
    groups = defaultdict(list)
    for degraded, clean, task in dataset:
        restored = restore(model, degraded.unsqueeze(0).to(args.device))[0]
        groups[task].append(scores(clean, restored))
    print("task,images,psnr,ssim")
    means = []
    for task in sorted(groups):
        psnr, ssim = np.mean(groups[task], axis=0)
        means.append((psnr, ssim))
        print(f"{task},{len(groups[task])},{psnr:.6f},{ssim:.6f}")
    psnr, ssim = np.mean(means, axis=0)
    print(f"macro,{len(dataset)},{psnr:.6f},{ssim:.6f}")


if __name__ == "__main__":
    main()
