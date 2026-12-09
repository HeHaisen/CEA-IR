"""Single-process and torchrun entry point for reconstruction training."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .checkpoints import save_snapshot
from .config import load_recipe
from .data.dataset import RestorationDataset
from .models import CEAIR
from .objectives import reconstruction_loss


def seed_epoch(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def train_epoch(model, loader, optimizer, recipe, device):
    model.train()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for degraded, clean, _ in loader:
        degraded, clean = degraded.to(device), clean.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = reconstruction_loss(model(degraded), clean, recipe.fft_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite reconstruction loss")
        loss.backward()
        optimizer.step()
        totals[0] += loss.detach() * len(clean)
        totals[1] += len(clean)
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


def run(args, device, rank, world):
    recipe = load_recipe(args.config, scale=args.scale, global_batch=args.global_batch)
    if recipe.global_batch % world:
        raise ValueError("Global batch size must be divisible by the number of processes")
    output = args.output
    snapshot = output / "last.pt"
    data_root = args.data.resolve()
    data_id = hashlib.sha256(os.fsencode(data_root)).hexdigest()
    metadata = dict(recipe=asdict(recipe), world_size=world, workers=args.workers,
                    data=data_id, torch=str(torch.__version__))
    # All ranks check the same directory. Process creation and failure handling
    # belong to torchrun; only rank zero writes run artifacts.
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty run directory or use --resume: {output}")
    if world > 1:
        dist.barrier()
    output.mkdir(parents=True, exist_ok=True)
    seed_epoch(recipe.seed)
    dataset = RestorationDataset(recipe.dataset, args.data, "train", recipe.crop)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=recipe.seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=recipe.global_batch // world, sampler=sampler,
                        num_workers=args.workers, drop_last=True)
    if not len(loader):
        raise ValueError("Training set is smaller than one global batch")
    model = CEAIR(recipe.scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe.epochs)
    start = 0
    if args.resume:
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        if saved["run"] not in (metadata, dict(metadata, data=str(data_root))):
            raise ValueError("Run settings differ from the snapshot")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start = saved["epoch"]
        del saved
    if rank == 0:
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    wrapped = model
    if world > 1:
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    for epoch in range(start, recipe.epochs):
        seed_epoch(recipe.seed + epoch * world + rank)
        sampler.set_epoch(epoch)
        dataset.patch_size = recipe.crop if epoch < 0.8 * recipe.epochs else recipe.final_crop
        loss = train_epoch(wrapped, loader, optimizer, recipe, device)
        scheduler.step()
        if rank == 0:
            save_snapshot(dict(run=metadata, epoch=epoch + 1, model=model.state_dict(),
                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), snapshot)
            print(f"epoch={epoch + 1}/{recipe.epochs} crop={dataset.patch_size} loss={loss:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", choices=("small", "base"))
    parser.add_argument("--global-batch", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Resume from OUTPUT/last.pt at an epoch boundary")
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        lock_path = args.output.parent / f".{args.output.name}.train.lock"
        lock = FileLock(lock_path, timeout=0) if rank == 0 else nullcontext()
        with lock:
            run(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
