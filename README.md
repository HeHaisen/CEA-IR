<div align="center">

# CEA-IR

### Continuous Expert Assembly<br>Instance-Conditioned Low-Rank Residuals for All-in-One Image Restoration

<p>
  Haisen He<sup>1</sup> &nbsp;·&nbsp;
  Xiangyu Zou<sup>2</sup> &nbsp;·&nbsp;
  SongLin Dong<sup>3</sup> &nbsp;·&nbsp;
  Heng Li<sup>3</sup> &nbsp;·&nbsp;
  Yihong Gong<sup>4</sup> &nbsp;·&nbsp;
  Zhiheng Ma<sup>3,*</sup>
</p>

<p>
  <sup>1</sup>Southern University of Science and Technology<br>
  <sup>2</sup>Shenzhen University &nbsp;·&nbsp;
  <sup>3</sup>Shenzhen University of Advanced Technology<br>
  <sup>4</sup>Xi'an Jiaotong University<br>
  <sub>* Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2605.06127"><img src="https://img.shields.io/badge/arXiv-2605.06127-B31B1B?style=flat-square" alt="arXiv: 2605.06127"></a>
  <a href="https://arxiv.org/pdf/2605.06127"><img src="https://img.shields.io/badge/Paper-PDF-2563EB?style=flat-square" alt="Read the paper PDF"></a>
  <a href="#release-status"><img src="https://img.shields.io/badge/Code-PyTorch-167D53?style=flat-square" alt="PyTorch implementation"></a>
</p>

**Image-conditioned components. Token-dependent restoration.**

[Overview](#overview) · [Quick start](#quick-start) · [Release status](#release-status) · [Citation](#citation)

</div>

---

## Overview

<p align="center">
  <a href="assets/architecture.png">
    <img src="assets/architecture.png" width="100%" alt="CEA architecture: a U-shaped restoration backbone, a Cross-Attention Hyper-Adapter generating routing bases and residual directions, and token-dependent continuous expert assembly.">
  </a>
</p>
<p align="center">
  <sub><b>Figure 2.</b> CEA combines a restoration backbone with a Cross-Attention Hyper-Adapter and continuous low-rank residual assembly. Click the figure to view it at full resolution.</sub>
</p>

**Continuous Expert Assembly (CEA)** adapts a shared image restoration backbone to unknown, spatially varying, and compositional degradations, without requiring degradation labels at inference time.

A lightweight **Cross-Attention Hyper-Adapter** probes intermediate spatial features and generates low-rank routing bases and residual directions. Each spatial token combines these image-conditioned components through dense signed coefficients to produce its own residual response.

| Component | Role |
| :--- | :--- |
| **Spatial probing** | Learnable queries extract degradation-relevant information from intermediate features. |
| **Dynamic low-rank factors** | Compact routing bases and residual directions are generated for each input. |
| **Continuous assembly** | Spatial tokens combine the generated components through dense signed affinities. |

This repository includes training and evaluation for **AIO-3**, **AIO-5**, and **CDD-11**.

## Quick start

From the repository root, install CEA-IR in a Python 3.11+ environment.
Place the AIO data under `datasets/AIO` using the [dataset layout](docs/training.md#dataset-layouts).

```sh
python -m pip install -e .
cea-train --config configs/aio3.toml --data datasets/AIO --output runs/aio3 --global-batch 4
```

This trains CEA-IR-S with a global batch of four. The trainer saves
`runs/aio3/last.pt` after each epoch. To restore an RGB image, pass that
checkpoint and the path to the input image.

```sh
cea-restore --checkpoint runs/aio3/last.pt --input input.png --output restored.png
```

The [training guide](docs/training.md) covers AIO-3, AIO-5, CDD-11 and custom
pairs, including multi-GPU training, resuming a run and evaluating a checkpoint.

## Release status

| Resource | Status |
| :--- | :--- |
| Paper | [Available on arXiv](https://arxiv.org/abs/2605.06127) |
| Model implementation | [CEA-IR-S and CEA-IR in PyTorch](src/cea_ir/models/) |
| Training configurations | [AIO-3](configs/aio3.toml) · [AIO-5](configs/aio5.toml) · [CDD-11](configs/cdd11.toml) |
| Setup, data layouts, evaluation and inference | [Training guide](docs/training.md) |

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@misc{he2026continuousexpertassembly,
  title         = {Continuous Expert Assembly: Instance-Conditioned Low-Rank Residuals for All-in-One Image Restoration},
  author        = {Haisen He and Xiangyu Zou and SongLin Dong and Heng Li and Yihong Gong and Zhiheng Ma},
  year          = {2026},
  eprint        = {2605.06127},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2605.06127},
  url           = {https://arxiv.org/abs/2605.06127}
}
```

## License

Code licensing is pending confirmation by the authors.
