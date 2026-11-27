"""
PottsMGNet-style baseline: a multigrid / operator-splitting unrolled network.

This is an independent re-implementation of the *idea* behind PottsMGNet
(Liu, Tai & Chan, SIAM J. Imaging Sciences 17(1):540-594, 2024): the Potts
segmentation model is discretised with a multigrid scheme plus operator
splitting, which yields an encoder-decoder architecture whose iterations are
soft-threshold dynamics.  We keep that skeleton -- a multiscale encoder/decoder
with learnable soft-threshold-dynamics iterations at the coarsest level -- so
the paper can compare the ADMM unrolling against an operator-splitting
unrolling under the same training protocol.

It deliberately does **not** claim to reproduce the reference numbers of the
original paper (two-phase Potts, different data); it is a family-representative
baseline trained and evaluated exactly like everything else here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class STDBlock(nn.Module):
    """Soft-threshold dynamics: ``x <- x + S_lambda(K * x)``."""

    def __init__(self, width: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(width, width, kernel, padding=kernel // 2)
        self.log_lam = nn.Parameter(torch.full((1, width, 1, 1), -3.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        lam = F.softplus(self.log_lam)
        norm = torch.sqrt((z * z).sum(1, keepdim=True) + 1e-8)
        shrink = torch.clamp(1.0 - lam / norm, min=0.0)
        return x + z * shrink


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.net = nn.Sequential(
            nn.Conv2d(cout * 2, cout, 3, padding=1),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
        return self.net(torch.cat([skip, x], dim=1))


class PottsMGNet(nn.Module):
    """Multigrid encoder-decoder with soft-threshold-dynamics iterations."""

    def __init__(self, n_phase: int = 4, n_stages: int = 8,
                 width: int = 16, depth: int = 3):
        super().__init__()
        self.n_phase = n_phase
        self.depth = depth
        self.stem = nn.Sequential(nn.Conv2d(1, width, 3, padding=1),
                                  nn.BatchNorm2d(width), nn.ReLU(inplace=True))

        self.downs = nn.ModuleList()
        c = width
        for i in range(depth):
            c = width * (2 ** (i + 1))
            self.downs.append(Down(c // 2, c))

        self.stds = nn.ModuleList([STDBlock(c) for _ in range(max(n_stages, 1))])

        self.ups = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.ups.append(Up(c, width * (2 ** i)))
            c = width * (2 ** i)

        self.head = nn.Conv2d(width, n_phase, 1)

    def forward(self, f: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = self.stem(f)
        skips = [x]
        for d in self.downs:
            x = d(x)
            skips.append(x)
        for s in self.stds:                       # coarsest-level iterations
            x = s(x)
        for u, skip in zip(self.ups, reversed(skips[:-1])):
            x = u(x, skip)
        prob = torch.softmax(self.head(x), dim=1)
        if mask is not None:
            bg = torch.zeros_like(prob)
            bg[:, 0:1] = 1.0
            prob = prob * mask + bg * (1 - mask)
        return prob
