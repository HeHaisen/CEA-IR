"""CEA-IR restoration backbone. Input and output are BCHW RGB tensors."""

import torch
from torch import nn

from .blocks import downsample, stage, upsample


class CEAIR(nn.Module):
    def __init__(self, scale="small"):
        super().__init__()
        if scale not in {"small", "base"}:
            raise ValueError("scale must be 'small' or 'base'")
        width = {"small": 32, "base": 48}[scale]
        self.patch_embed = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.enc = nn.ModuleList()
        for level, depth in enumerate((4, 6, 6)):
            dim = width * 2**level
            self.enc.append(nn.ModuleList([stage(dim, 2**level, depth), downsample(dim)]))
        self.latent = stage(8 * width, 8, 8)
        self.dec = nn.ModuleList()
        # Decoder stages run from coarse to fine.
        for level, depth in zip((2, 1, 0), (4, 4, 2)):
            dim = width * 2**level
            self.dec.append(nn.ModuleList([
                upsample(2 * dim), nn.Conv2d(2 * dim, dim, 1, bias=False),
                stage(dim, 2**level, depth, decoder=True),
            ]))
        self.refinement = stage(width, 1, 4)
        self.output = nn.Conv2d(width, 3, 3, padding=1, bias=False)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or any(n % 8 for n in image.shape[-2:]):
            raise ValueError("Expected BCHW RGB input with spatial dimensions divisible by 8")
        x = self.patch_embed(image)
        skips = []
        for blocks, down in self.enc:
            x = blocks(x)
            skips.append(x)
            x = down(x)
        x = self.latent(x)
        for up, fusion, blocks in self.dec:
            x = blocks(fusion(torch.cat((up(x), skips.pop()), dim=1)))
        return image + self.output(self.refinement(x))
