import torch
from torch.nn import functional as F


def reconstruction_loss(prediction, target, fft_weight):
    spatial = F.l1_loss(prediction, target)
    pred_fft = torch.view_as_real(torch.fft.rfft2(prediction.float()))
    target_fft = torch.view_as_real(torch.fft.rfft2(target.float()))
    return spatial + fft_weight * F.l1_loss(pred_fft, target_fft)
