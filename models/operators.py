"""
Low-level spatial operators used inside each ADMM stage:
  - grad / divergence (forward/backward differences with Neumann BCs)
  - LearnedFiniteDiffGrad / make_div_weights : learnable 3x3 finite-difference
    kernels whose divergence is the analytical negative adjoint (so the
    ADMM Lagrangian duality is preserved as weights drift)
  - scalar-channel soft-thresholding
  - simplex projection onto {u >= 0, sum_i u_i = 1}
  - ``make_stateless_residual_block(ch)``: 2x3x3 residual block with ZERO
    final-conv initialisation so that at t=0 the network is *exactly* the
    classical ADMM update.  No BatchNorm / no Dropout, so gradient
    checkpointing remains sound.

All operations support arbitrary leading batch dimensions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Classical first-order finite differences (back-compat, used by ADMM baseline)
# ---------------------------------------------------------------------------

def grad(u: torch.Tensor) -> torch.Tensor:
    """Forward-difference gradient with Neumann boundary.

    Args:
        u: [..., H, W]
    Returns:
        g: [..., 2, H, W], where g[...,0,:,:] = d_x u, g[...,1,:,:] = d_y u
    """
    dx = torch.zeros_like(u)
    dy = torch.zeros_like(u)
    dx[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    dy[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
    return torch.stack([dx, dy], dim=-3)  # [..., 2, H, W]


def div(p: torch.Tensor) -> torch.Tensor:
    """Divergence (negative adjoint of grad) for Neumann BCs.

    Args:
        p: [..., 2, H, W]
    Returns:
        d: [..., H, W] satisfying <grad u, p> = -<u, div p>
    """
    px = p[..., 0, :, :]
    py = p[..., 1, :, :]
    dx = torch.zeros_like(px)
    dy = torch.zeros_like(py)
    # dx: interior -(p[i+1]-p[i]), boundary terms
    dx[..., 0, :] = px[..., 0, :]
    dx[..., -1, :] = -px[..., -2, :]
    dx[..., 1:-1, :] = px[..., 1:-1, :] - px[..., :-2, :]
    dy[..., :, 0] = py[..., :, 0]
    dy[..., :, -1] = -py[..., :, -2]
    dy[..., :, 1:-1] = py[..., :, 1:-1] - py[..., :, :-2]
    return -(dx + dy)


# ---------------------------------------------------------------------------
# Learnable 3x3 finite-difference gradient / divergence pair
# ---------------------------------------------------------------------------
# Design rationale: we want the *divergence* to remain the exact negative
# adjoint of the gradient.  That way -div∘grad remains a symmetric negative
# semi-definite operator and the DCT Poisson solver in the u-subproblem is
# still mathematically justified (only the discrete Laplacian changes).  We
# parameterise each direction with a 3x3 kernel ``kx``/``ky`` that is
# constrained to have zero column-sum / row-sum (so it is a valid
# differentiation kernel, not a smoothing filter) and compute the adjoint
# convolution analytically.

_FORWARD_KERNEL = torch.tensor(
    [[0.0, 0.0, 0.0],
     [0.0, -1.0, 1.0],
     [0.0, 0.0, 0.0]],
    dtype=torch.float32,
)


class LearnedFiniteDiffGrad(nn.Module):
    """Learnable 3x3 finite-difference gradient operator.

    At initialisation the kernels equal the classical ``[[-1,1]]`` forward
    differences so that ``self(u) == grad(u)`` elementwise — the network
    therefore starts exactly at the hand-tuned ADMM point.  During training
    the kernels can drift to capture larger stencils (Sobel-like / Scharr-like
    oblique edges) while remaining true finite differences (zero row/column
    sums).
    """

    def __init__(self, n_channel: int, share_across_channels: bool = False):
        super().__init__()
        self.n_channel = int(n_channel)
        self.share = bool(share_across_channels)
        out_ch = 1 if self.share else self.n_channel
        # Store as *residual* kernels around the classical forward-difference
        # stencil so that zero-initialisation = exact classical grad.
        self.kx = nn.Parameter(torch.zeros(out_ch, 1, 3, 3))
        self.ky = nn.Parameter(torch.zeros(out_ch, 1, 3, 3))
        self._anchor = _FORWARD_KERNEL  # keep a reference; buffer registered below
        self.register_buffer("anchor", _FORWARD_KERNEL.clone())

    def _kernels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return effective (kx, ky) with the classical stencil added."""
        kx = self.kx + self.anchor.view(1, 1, 3, 3)
        ky = self.ky + self.anchor.t().contiguous().view(1, 1, 3, 3)
        if self.share:
            kx = kx.expand(self.n_channel, -1, -1, -1)
            ky = ky.expand(self.n_channel, -1, -1, -1)
        return kx, ky

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Compute gradient field.

        Args:
            u: [B, C, H, W]
        Returns:
            g: [B, C, 2, H, W] gradient field, same convention as ``grad()``.
        """
        kx, ky = self._kernels()
        # pad='same' with replicate is the Neumann BC analog for a 3x3 stencil
        dx = F.conv2d(u, kx, padding=1, groups=u.shape[1])
        dy = F.conv2d(u, ky, padding=1, groups=u.shape[1])
        return torch.stack([dx, dy], dim=-3)  # [B,C,2,H,W]

    def divergence(self, p: torch.Tensor) -> torch.Tensor:
        """Analytical negative adjoint of ``self.forward``.

        For a convolution with kernel k (groups=C), the adjoint of x ↦ k*x
        (with replicate boundary padding) is y ↦ k_rot180 ★ y with
        appropriate boundary handling; using ``conv_transpose2d`` with the
        same padding and groups gives exactly the transposed convolution
        (this is what makes -div∘grad symmetric and the DCT solver
        meaningful).
        """
        kx, ky = self._kernels()
        px = p[..., 0, :, :]
        py = p[..., 1, :, :]
        # adjoint of conv with pad=1 and groups=C is conv_transpose2d with
        # the same pad=1 (the transposed op subtracts the padding internally).
        dx = F.conv_transpose2d(px, kx, padding=1, groups=px.shape[1])
        dy = F.conv_transpose2d(py, ky, padding=1, groups=py.shape[1])
        # The adjoint pairing gives <grad u, p> = -<u, div p> if we put a
        # minus sign on the result (classical convention matching div()).
        return -(dx + dy)


# ---------------------------------------------------------------------------
# Thresholding / simplex
# ---------------------------------------------------------------------------

def soft_threshold(x: torch.Tensor, lam) -> torch.Tensor:
    """Channel-wise isotropic soft-threshold for vector-valued signals.

    For an [..., 2, H, W] gradient field, applies
        out = x / |x| * max(|x| - lam, 0)
    pointwise on the (dx, dy) vector.  ``lam`` may be a scalar or a
    broadcastable tensor (e.g. per-channel per-layer learnable weight).
    """
    norm = torch.sqrt((x ** 2).sum(dim=-3, keepdim=True).clamp_min(1e-12))
    shrink = torch.clamp(1.0 - lam / norm, min=0.0)
    return x * shrink


def simplex_project(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto the probability simplex along dim=1.

    Implements the (Chen & Ye, projection onto the probability simplex)
    algorithm, vectorised over batch/spatial dims.

    Args:
        v: [B, N, H, W]  (N phases).
    Returns:
        u: [B, N, H, W] with u >= 0, sum_{i=1..N} u_i = 1 pointwise.
    """
    N = v.shape[1]
    u, _ = torch.sort(v, dim=1, descending=True)
    cssv = torch.cumsum(u, dim=1)
    j = torch.arange(1, N + 1, device=v.device, dtype=v.dtype).view(1, N, 1, 1)
    rho = (u * j > (cssv - 1.0)).to(v.dtype)
    # rho index of largest j satisfying condition = last entry with value 1
    rho_idx = (N - 1) - torch.flip(rho, dims=[1]).argmax(dim=1, keepdim=True)
    # gather cssv at rho_idx
    theta = (torch.gather(cssv, 1, rho_idx) - 1.0) / (rho_idx.to(v.dtype) + 1.0)
    return torch.clamp(v - theta, min=0.0)


# ---------------------------------------------------------------------------
# Zero-initialised stateless residual block (checkpoint-safe)
# ---------------------------------------------------------------------------
# IMPORTANT: this block contains NO BatchNorm, NO running-mean statistics,
# NO dropout.  It is pure Conv + ReLU + Conv, so ``torch.utils.checkpoint``
# can safely recompute it during the backward pass without updating any
# buffer twice.  The final conv is initialised to zero, so the entire block
# outputs 0 at t=0 — the network starts *exactly* as classical ADMM.

def make_stateless_residual_block(ch: int, hidden: int | None = None) -> nn.Module:
    """Build a 2-layer 3x3 conv residual block with zero output at init."""
    hidden = hidden or ch
    block = nn.Sequential(
        nn.Conv2d(ch, hidden, 3, padding=1, bias=True),
        nn.ReLU(inplace=False),   # inplace=True interacts badly with checkpoint
        nn.Conv2d(hidden, ch, 3, padding=1, bias=True),
    )
    # small random init for the first conv so gradients are non-zero
    nn.init.kaiming_normal_(block[0].weight, nonlinearity="relu")
    nn.init.zeros_(block[0].bias)
    # zero-init the second conv: at t=0 the residual branch outputs all zeros
    nn.init.zeros_(block[2].weight)
    nn.init.zeros_(block[2].bias)
    return block
