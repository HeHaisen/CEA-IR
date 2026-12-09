# Training CEA-IR

## Install

Run the commands from the repository root in a Python 3.11+ environment. For
GPU training, install a PyTorch build compatible with your GPU first.

```sh
python -m pip install -e .
```

## Dataset layouts

Pass the local dataset root with `--data`. Input and target images are read as RGB.

| Dataset | Folders relative to the supplied root |
| --- | --- |
| AIO denoising | `train/Denoise/{BSD400,WaterlooED}` supplies clean images. The loader synthesizes noise at σ = 15, 25 and 50. Evaluation reads `test/Denoise/CBSD68/{original_png,noisy15,noisy25,noisy50}`. |
| AIO dehazing | `train/Dehaze/OTS_BETA/{haze,clear}` or `OTS_ALPHA`. Test pairs live in `test/Dehaze/STOS/outdoor/{hazy,clear}`. An input name may append haze parameters after the clean image stem. |
| AIO deraining | `train/Derain/RainTrainL` and `test/Derain/Rain100L`. Use `rain-*.png` and matching `norain-*.png`. Inputs may also be under `rainy/`. The loader supports same-name `rainy/` and `gt/` pairs. |
| AIO-5 deblurring | Under both `train/Deblur` and `test/Deblur`, each scene contains same-name `blur/` and `sharp/` images. |
| AIO-5 low light | Both splits use `Enhance/LOL-v1/{low,high}` with matching names. |
| CDD-11 | `CDD-11_train/` and `test/` (or `CDD-11_test/`) each contain `clear/` and eleven degradation folders. Each degraded filename matches its clear target. |
| Custom RGB pairs | `train/{input,target}` and `test/{input,target}` with matching names and dimensions. Set `dataset = "paired"` in a copy of a recipe. |

## Train

| Recipe | Dataset | Epochs | Crop size in pixels |
| --- | --- | ---: | --- |
| `configs/aio3.toml` | AIO-3 | 120 | 128 × 128 for 96 epochs, then 192 × 192 for 24 |
| `configs/aio5.toml` | AIO-5 | 120 | 128 × 128 for 96 epochs, then 192 × 192 for 24 |
| `configs/cdd11.toml` | CDD-11 | 200 | 128 × 128 for 160 epochs, then 192 × 192 for 40 |

All three recipes train the small model from scratch using AdamW, a global
batch of 64, an initial learning rate of 0.0005, cosine decay, weight decay of
0.01 and seed 42. Training minimizes pixel L1 plus 0.1 times the mean absolute
difference of the real and imaginary components of the one-sided 2D FFT.
The loader applies the same random crop, rotation and flip to both images in a pair.

For a single GPU, set the global batch to fit the device and choose an empty run directory.

```sh
cea-train --config configs/cdd11.toml --data datasets/CDD-11 \
  --output runs/cdd11-small --global-batch 4
```

For four GPUs, the default global batch of 64 gives 16 images per process.

```sh
torchrun --standalone --nproc-per-node=4 -m cea_ir.train \
  --config configs/aio3.toml --data datasets/AIO --output runs/aio3
```

To train the base model, add `--scale base` and use a separate output directory.
For CPU training, pass `--device cpu`.

### Resume a run

The trainer writes the resolved run settings to `run.json` and saves the model,
optimizer, scheduler and epoch number to `last.pt` after each completed epoch.
To continue from that checkpoint, repeat the original command with `--resume`.
Use the same output directory, data path, recipe, batch size, process and
worker counts, and PyTorch version.

## Evaluation and inference

```sh
cea-evaluate --dataset aio3 --data datasets/AIO --checkpoint runs/aio3/last.pt
cea-restore --checkpoint runs/aio3/last.pt --input input.png --output restored.png
```

Pass `--scale base` to either command for a base checkpoint. Inference pads
images on the right and bottom to multiples of eight, then crops to the input
size. Evaluation uses full-resolution RGB, clamps the prediction to [0, 1],
and computes PSNR and scikit-image's channel-averaged, uniform-window SSIM
per image. The final row averages the task means. AIO-3 reports denoising at
three noise levels. AIO-5 uses σ = 25 in its five-task mean. Metrics are
computed on floating-point predictions before saving 8-bit images.
