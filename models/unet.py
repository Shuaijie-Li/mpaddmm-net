"""
A compact 2-D U-Net baseline for multi-phase IBSR segmentation.

Architecture follows Ronneberger et al. (2015) with the usual adaptations for
small medical datasets: base width 16, four down/up levels, batch-norm after
every convolution.  The network returns raw logits ``[B, n_class, H, W]`` and is
trained with the same cross-entropy / Dice protocol as the unrolled model so the
comparison is as fair as the architecture family allows.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv 3x3 -> BN -> ReLU) x 2."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Standard encoder-decoder U-Net.

    Parameters
    ----------
    in_ch : int      input channels (1 for greyscale MRI)
    n_class : int    number of output classes
    base : int       width of the first level; doubles at every level
    depth : int      number of pooling levels (4 -> 4 down / 4 up stages)
    """

    def __init__(self, in_ch: int = 1, n_class: int = 4,
                 base: int = 16, depth: int = 4):
        super().__init__()
        self.n_class = n_class
        widths = [base * (2 ** i) for i in range(depth + 1)]

        self.enc = nn.ModuleList()
        c = in_ch
        for w in widths[:-1]:
            self.enc.append(DoubleConv(c, w))
            c = w
        self.bottleneck = DoubleConv(widths[-2], widths[-1])

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.up.append(nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2))
            self.dec.append(DoubleConv(widths[i] * 2, widths[i]))

        self.head = nn.Conv2d(widths[0], n_class, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for enc in self.enc:
            x = enc(x)
            feats.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(feats)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:        # odd input sizes
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                  align_corners=False)
            x = dec(torch.cat([skip, x], dim=1))
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
