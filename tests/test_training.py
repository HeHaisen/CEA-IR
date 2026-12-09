from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from cea_ir import train
from cea_ir.config import Recipe, load_recipe
from cea_ir.data.dataset import RestorationDataset


def write_pair(root, split, index):
    array = np.random.default_rng(index).integers(0, 255, size=(19, 21, 3), dtype=np.uint8)
    for folder in ("input", "target"):
        path = root / split / folder / f"{index}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)


def test_aligned_pairs(tmp_path):
    write_pair(tmp_path, "train", 0)
    ds = RestorationDataset("paired", tmp_path, "train", 24)
    image, target, _ = ds[0]
    assert image.shape == (3, 24, 24)
    torch.testing.assert_close(image, target)
    ds.samples[0].target.unlink()
    with pytest.raises(FileNotFoundError):
        RestorationDataset("paired", tmp_path, "train")


def test_shipped_configs():
    for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.toml"):
        assert load_recipe(path).dataset == path.stem
    with pytest.raises(ValueError, match="divisible"):
        replace(Recipe(dataset="aio3", epochs=1), crop=17)


def test_epoch_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    for i in range(2):
        write_pair(tmp_path, "train", i)
    config = tmp_path / "recipe.toml"
    config.write_text('dataset="paired"\nepochs=2\nglobal_batch=1\ncrop=8\nfinal_crop=16\n')
    # Exercise the training/checkpoint lifecycle with a small restoration model.
    monkeypatch.setattr(train, "CEAIR", lambda _: torch.nn.Conv2d(3, 3, 3, padding=1))
    args = SimpleNamespace(config=config, data=tmp_path, output=tmp_path / "full", scale=None,
                           global_batch=None, workers=0, resume=False)
    train.run(args, torch.device("cpu"), 0, 1)
    expected = torch.load(args.output / "last.pt", weights_only=True)
    settings = json.loads((args.output / "run.json").read_text())
    assert settings == expected["run"]
    assert str(args.data.resolve()) not in json.dumps(settings)
    args.output = tmp_path / "resumed"
    save = train.save_snapshot

    def stop_after_epoch(payload, path):
        save(payload, path)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train, "save_snapshot", stop_after_epoch)
        with pytest.raises(InterruptedError):
            train.run(args, torch.device("cpu"), 0, 1)
    args.resume = True
    train.run(args, torch.device("cpu"), 0, 1)
    actual = torch.load(args.output / "last.pt", weights_only=True)
    assert actual["epoch"] == 2
    for key, value in expected["model"].items():
        torch.testing.assert_close(actual["model"][key], value, rtol=0, atol=0)
    assert actual["scheduler"] == expected["scheduler"]
