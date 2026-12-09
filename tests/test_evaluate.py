import numpy as np
import pytest
from skimage.metrics import structural_similarity
import torch

from cea_ir.evaluate import scores


def test_rgb_metrics():
    rng = np.random.default_rng(15)
    reference = rng.random((16, 16, 3), dtype=np.float32)
    predicted = np.clip(reference + 0.1, 0, 1)
    clean, restored = (torch.from_numpy(x).permute(2, 0, 1) for x in (reference, predicted))
    psnr, ssim = scores(clean, restored)
    assert psnr == pytest.approx(-10 * np.log10(np.mean((predicted - reference) ** 2)))
    expected = np.mean([structural_similarity(reference[..., i], predicted[..., i], data_range=1.0) for i in range(3)])
    assert ssim == pytest.approx(expected)
