"""
Differentiable 2D orthonormal DCT-II/III via explicit matrix form,
and a Neumann-Poisson solver.

Why matrices instead of the FFT trick?  Because the DCT matrix is exact
to machine precision for any N, trivially differentiable (just matrix
multiplication), and for image sizes used in medical imaging
(H, W <= 512) the cost is negligible.  Forward transforms match
scipy.fftpack.dct/idct (norm='ortho') to within 1e-12 in float64 and
1e-5 in float32.

Poisson solve:
    (-Δ + τ I) u = b, Neumann BC on [0,H]x[0,W], grid spacing = 1.
    Diagonalized in the DCT basis:
        U_hat = B_hat / (λ_h[k] + λ_w[l] + τ),
    where λ_h[k] = (2 sin(πk/(2H)))^2, similarly λ_w[l].
"""

import math
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------- cache --
_DCT_CACHE: dict = {}


def _get_dct_matrix(N: int, device, dtype, inverse: bool = False) -> torch.Tensor:
    """Return the N×N orthonormal DCT-II matrix (or its transpose, DCT-III)."""
    key = (N, str(device), dtype, inverse)
    if key in _DCT_CACHE:
        return _DCT_CACHE[key]
    n = torch.arange(N, device=device, dtype=torch.float64)
    k = torch.arange(N, device=device, dtype=torch.float64)
    # DCT-II (unnormalised): C[k,n] = cos(π k (2n+1)/(2N))
    C = torch.cos(math.pi * k[:, None] * (2 * n[None, :] + 1) / (2 * N))
    # orthonormal scaling
    s = torch.full((N,), math.sqrt(2.0 / N), device=device, dtype=torch.float64)
    s[0] = 1.0 / math.sqrt(N)
    C = C * s[:, None]
    if inverse:
        C = C.t().contiguous()     # orthonormal ⇒ C^{-1} = C^T
    C = C.to(dtype)
    _DCT_CACHE[key] = C
    return C


def _apply_1d(x: torch.Tensor, mat: torch.Tensor, dim: int) -> torch.Tensor:
    """Apply 1D transform matrix ``mat`` along axis ``dim``.

    Uses einsum so that arbitrary leading batch dims are preserved.
    """
    N = x.shape[dim]
    assert mat.shape == (N, N)
    # Bring target axis to position -1
    if dim != -1:
        x = x.transpose(dim, -1).contiguous()
    # x : [..., N]; we need y[...,k] = sum_n mat[k,n] x[...,n]
    y = torch.matmul(x, mat.t())
    if dim != -1:
        y = y.transpose(dim, -1).contiguous()
    return y


def _dct1(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    mat = _get_dct_matrix(x.shape[dim], x.device, x.dtype, inverse=False)
    return _apply_1d(x, mat, dim)


def _idct1(X: torch.Tensor, dim: int = -1) -> torch.Tensor:
    mat = _get_dct_matrix(X.shape[dim], X.device, X.dtype, inverse=True)
    return _apply_1d(X, mat, dim)


def dct2(x: torch.Tensor) -> torch.Tensor:
    """Separable 2D orthonormal DCT-II on the last two dims."""
    return _dct1(_dct1(x, dim=-1), dim=-2)


def idct2(X: torch.Tensor) -> torch.Tensor:
    """Separable 2D orthonormal DCT-III (inverse of dct2)."""
    return _idct1(_idct1(X, dim=-1), dim=-2)


def clear_dct_cache():
    global _DCT_CACHE
    _DCT_CACHE = {}


# ----------------------------------------------------- Neumann Laplacian --
def neumann_laplacian_eigs(H: int, W: int, device, dtype) -> torch.Tensor:
    k = torch.arange(H, device=device, dtype=dtype)
    l = torch.arange(W, device=device, dtype=dtype)
    lam_h = (2 * torch.sin(math.pi * k / (2 * H))) ** 2
    lam_w = (2 * torch.sin(math.pi * l / (2 * W))) ** 2
    return lam_h[:, None] + lam_w[None, :]


# --------------------------------------------------------- Poisson solve --
def poisson_solve(b: torch.Tensor, tau) -> torch.Tensor:
    """Solve (-Δ + τ I) u = b with Neumann BCs via DCT."""
    H, W = b.shape[-2], b.shape[-1]
    LAM = neumann_laplacian_eigs(H, W, b.device, b.dtype)
    tau_t = torch.as_tensor(tau, device=b.device, dtype=b.dtype)
    B = dct2(b)
    U = B / (LAM + tau_t)
    return idct2(U)
