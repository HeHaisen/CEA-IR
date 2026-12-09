"""Resolve benchmark layouts into explicit input/target pairs before training."""

from dataclasses import dataclass
from pathlib import Path

from .images import images


@dataclass(frozen=True)
class Sample:
    input: Path | None
    target: Path
    task: str
    sigma: int = 0


def paired(inputs, targets, task):
    samples = []
    for path in images(inputs):
        target = targets / path.name
        if not target.is_file():
            raise FileNotFoundError(f"Missing target for {path}: {target}")
        samples.append(Sample(path, target, task))
    return samples


def _rain(root):
    if (root / "gt").is_dir():
        return paired(root / "rainy", root / "gt", "derain")
    result = []
    inputs = root / "rainy" if (root / "rainy").is_dir() else root
    for path in images(inputs):
        if path.name.startswith("rain-"):
            target = root / path.name.replace("rain-", "norain-", 1)
            if not target.is_file():
                raise FileNotFoundError(target)
            result.append(Sample(path, target, "derain"))
    return result


def _haze(root, input_name):
    clear = {p.stem: p for p in images(root / "clear", recursive=True)}
    result = []
    for path in images(root / input_name, recursive=True):
        stem = path.stem
        while stem not in clear and "_" in stem:
            stem = stem.rsplit("_", 1)[0]
        if stem not in clear:
            raise FileNotFoundError(f"Missing clear image for {path}")
        result.append(Sample(path, clear[stem], "dehaze"))
    return result


def aio_test_pairs(folder):
    haze = _haze(folder / "Dehaze" / "STOS" / "outdoor", "hazy")
    rain = _rain(folder / "Derain" / "Rain100L")
    return haze + rain


def aio(root, split, tasks):
    folder = root / split
    if split == "train":
        noise = [Sample(None, path, f"denoise_{sigma}", sigma)
                 for sigma in (15, 25, 50) for source in ("BSD400", "WaterlooED")
                 for path in images(folder / "Denoise" / source)]
        haze = folder / "Dehaze" / "OTS_BETA"
        if not haze.is_dir():
            haze = folder / "Dehaze" / "OTS_ALPHA"
        samples = noise * 3 + _haze(haze, "haze") + _rain(folder / "Derain" / "RainTrainL") * 120
    else:
        denoise = folder / "Denoise" / "CBSD68"
        levels = (25,) if tasks == 5 else (15, 25, 50)
        samples = [sample for sigma in levels
                   for sample in paired(denoise / f"noisy{sigma}", denoise / "original_png", f"denoise_{sigma}")]
        samples += aio_test_pairs(folder)
    required = {"denoise_15", "denoise_25", "denoise_50", "dehaze", "derain"}
    if tasks == 5:
        blur = [sample for scene in sorted((folder / "Deblur").glob("*"))
                for sample in paired(scene / "blur", scene / "sharp", "deblur")]
        low = folder / "Enhance" / "LOL-v1"
        samples += blur * (10 if split == "train" else 1)
        samples += paired(low / "low", low / "high", "enhance") * (20 if split == "train" else 1)
        required.update(("deblur", "enhance"))
        if split == "test":
            required.difference_update(("denoise_15", "denoise_50"))
    missing = required.difference(s.task for s in samples)
    if missing:
        raise ValueError(f"Missing tasks in {folder}: {sorted(missing)}")
    return samples


def benchmark_samples(name, root, split):
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown split {split}")
    root = Path(root)
    if name in {"aio3", "aio5"}:
        return aio(root, split, int(name[-1]))
    if name == "cdd11":
        folder = root / ("CDD-11_train" if split == "train" else "test")
        if split == "test" and not folder.exists():
            folder = root / "CDD-11_test"
        groups = sorted(p for p in folder.iterdir() if p.is_dir() and p.name != "clear")
        if len(groups) != 11:
            raise ValueError(f"Expected 11 degradation folders in {folder}, found {len(groups)}")
        samples = []
        for group in groups:
            subset = paired(group, folder / "clear", group.name)
            if not subset:
                raise ValueError(f"No images in {group}")
            samples.extend(subset)
        return samples * (5 if split == "train" else 1)
    if name == "paired":
        return paired(root / split / "input", root / split / "target", "paired")
    raise ValueError(f"Unknown benchmark {name}")
