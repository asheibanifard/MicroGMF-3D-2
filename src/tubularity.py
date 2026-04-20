"""
Tubularity measure for neurite / branch detection.

For each voxel i the tubular score is:

    L_tube(i) = (λ_{i,1} + ε) / (λ_{i,2} + λ_{i,3})

where λ_{i,1} ≥ λ_{i,2} ≥ λ_{i,3} are the eigenvalues of the local
Hessian matrix (sorted descending by magnitude).

This rewards voxels where one eigenvalue dominates the other two:

    λ_{i,1} >> λ_{i,2}, λ_{i,3}   →  line / branch structure

Pipeline:
  1. Smooth input volume with a Gaussian kernel (σ controls scale)
  2. Compute the 3×3 Hessian at every voxel via second-order convolutions
  3. Compute eigenvalues analytically (closed-form 3×3 symmetric)
  4. Sort eigenvalues and apply the tubularity formula
  5. Optionally apply multi-scale fusion across several σ values

References:
  Frangi et al. (1998) — Multiscale vessel enhancement filtering
  Meijering et al. (2004) — Neurite tracing in fluorescence microscopy
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1. Gaussian smoothing kernel
# ─────────────────────────────────────────────────────────────────────────────

def gaussian_kernel_3d(sigma: float, truncate: float = 3.0) -> torch.Tensor:
    """
    Returns a 3-D Gaussian kernel normalised to unit sum.

    kernel_size is set to 2 * ceil(truncate * sigma) + 1 so that
    3σ of the distribution is always captured.
    """
    radius = int(truncate * sigma + 0.5)
    size   = 2 * radius + 1
    coords = torch.arange(size, dtype=torch.float32) - radius
    g1d    = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d   /= g1d.sum()
    kernel = g1d[:, None, None] * g1d[None, :, None] * g1d[None, None, :]  # (D,H,W)
    return kernel


def smooth_3d(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Gaussian smooth a (B, 1, D, H, W) volume.
    Uses separable 1-D convolutions for efficiency.
    """
    if sigma <= 0:
        return volume

    radius  = int(3.0 * sigma + 0.5)
    size    = 2 * radius + 1
    coords  = torch.arange(size, dtype=volume.dtype, device=volume.device) - radius
    g1d     = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d    /= g1d.sum()
    pad     = radius

    # Depth
    k = g1d.view(1, 1, size, 1, 1)
    v = F.conv3d(volume, k, padding=(pad, 0, 0))
    # Height
    k = g1d.view(1, 1, 1, size, 1)
    v = F.conv3d(v, k, padding=(0, pad, 0))
    # Width
    k = g1d.view(1, 1, 1, 1, size)
    v = F.conv3d(v, k, padding=(0, 0, pad))
    return v


# ─────────────────────────────────────────────────────────────────────────────
# 2. Hessian via finite-difference second derivatives
# ─────────────────────────────────────────────────────────────────────────────

def hessian_3d(volume: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Compute all six unique entries of the symmetric 3×3 Hessian at every voxel.

    Input : (B, 1, D, H, W)
    Output: dict with keys 'dd', 'dh', 'dw', 'dh2', 'dw2', 'dd2'
            each of shape (B, 1, D, H, W)

    Central-difference stencil:
        f''(x) ≈ f(x+1) - 2·f(x) + f(x-1)
        f''(x,y) ≈ [f(x+1,y+1) - f(x+1,y-1) - f(x-1,y+1) + f(x-1,y-1)] / 4
    """
    v = volume

    # Second-order diagonal terms
    Hdd = F.pad(v, (0,0,0,0,1,1))
    Hdd = Hdd[:, :, 2:, :, :] - 2*v + Hdd[:, :, :-2, :, :]

    Hhh = F.pad(v, (0,0,1,1,0,0))
    Hhh = Hhh[:, :, :, 2:, :] - 2*v + Hhh[:, :, :, :-2, :]

    Hww = F.pad(v, (1,1,0,0,0,0))
    Hww = Hww[:, :, :, :, 2:] - 2*v + Hww[:, :, :, :, :-2]

    # Cross-terms (mixed partials)
    vp = F.pad(v, (1,1,1,1,0,0))
    Hhw = (vp[:,:,:,2:,2:] - vp[:,:,:,2:,:-2]
         - vp[:,:,:,:-2,2:] + vp[:,:,:,:-2,:-2]) / 4.0

    vp = F.pad(v, (1,1,0,0,1,1))
    Hdw = (vp[:,:,2:,:,2:] - vp[:,:,2:,:,:-2]
         - vp[:,:,:-2,:,2:] + vp[:,:,:-2,:,:-2]) / 4.0

    vp = F.pad(v, (0,0,1,1,1,1))
    Hdh = (vp[:,:,2:,2:,:] - vp[:,:,2:,:-2,:]
         - vp[:,:,:-2,2:,:] + vp[:,:,:-2,:-2,:]) / 4.0

    return {"dd": Hdd, "hh": Hhh, "ww": Hww,
            "dh": Hdh, "dw": Hdw, "hw": Hhw}


# ─────────────────────────────────────────────────────────────────────────────
# 3. Closed-form eigenvalues of a 3×3 symmetric matrix
# ─────────────────────────────────────────────────────────────────────────────

def symmetric_eig_3x3(H: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Compute the three real eigenvalues of the symmetric 3×3 Hessian at every
    voxel using the analytical method (Cardano's formula / trigonometric form).

    Returns: (B, 3, D, H, W) — eigenvalues sorted descending by ABSOLUTE VALUE
             so |λ1| ≥ |λ2| ≥ |λ3|.

    Sorting by magnitude rather than signed value is critical for fluorescence
    microscopy where bright neurites produce large NEGATIVE perpendicular
    eigenvalues — we care about curvature magnitude, not sign.
    """
    a = H["dd"].squeeze(1)   # (B, D, H, W)
    b = H["hh"].squeeze(1)
    c = H["ww"].squeeze(1)
    d = H["dh"].squeeze(1)
    e = H["dw"].squeeze(1)
    f = H["hw"].squeeze(1)

    # Characteristic polynomial coefficients for [[a,d,e],[d,b,f],[e,f,c]]
    p = a + b + c                                            # trace
    q = a*b + a*c + b*c - d*d - e*e - f*f
    r = a*(b*c - f*f) - d*(d*c - f*e) + e*(d*f - b*e)      # determinant

    # Cardano trigonometric solution
    p2  = (p*p - 3.0*q).clamp(min=0.0)
    phi = torch.acos(
        ((2.0*p**3 - 9.0*p*q + 27.0*r) / (2.0 * (p2**1.5 + 1e-15))).clamp(-1.0, 1.0)
    ) / 3.0

    sq  = (2.0 / 3.0) * torch.sqrt(p2)
    p3  = p / 3.0

    lam1 = p3 + sq * torch.cos(phi)
    lam2 = p3 + sq * torch.cos(phi + 2.0 * torch.pi / 3.0)
    lam3 = p3 + sq * torch.cos(phi - 2.0 * torch.pi / 3.0)

    # Stack then sort by ABSOLUTE VALUE descending: |λ1| ≥ |λ2| ≥ |λ3|
    eigs = torch.stack([lam1, lam2, lam3], dim=1)           # (B, 3, D, H, W)
    order = eigs.abs().argsort(dim=1, descending=True)
    eigs  = eigs.gather(1, order)
    return eigs


# ─────────────────────────────────────────────────────────────────────────────
# 4. Tubularity score
# ─────────────────────────────────────────────────────────────────────────────

def tubularity_score(
    eigs: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    L_tube(i) = (|λ_{i,1}| + ε) / (|λ_{i,2}| + |λ_{i,3}| + ε)

    Eigenvalues are sorted so |λ1| ≥ |λ2| ≥ |λ3|.

    This rewards voxels where one curvature direction strongly dominates
    the other two — the signature of a branch / neurite in 3-D:

        λ_{i,1} >> λ_{i,2}, λ_{i,3}   →  L_tube >> 1   (branch)
        |λ1| ≈ |λ2| >> |λ3|           →  L_tube ≈ 1    (sheet)
        |λ1| ≈ |λ2| ≈ |λ3|            →  L_tube ≈ 0.5  (blob)
        all near zero (background)     →  L_tube ≈ 1    (suppressed by vessel mask)

    Input : (B, 3, D, H, W)   — eigenvalues sorted by |·| descending
    Output: (B, 1, D, H, W)   — scores in [0, ∞)
    """
    a1 = eigs[:, 0:1].abs()   # largest magnitude eigenvalue
    a2 = eigs[:, 1:2].abs()
    a3 = eigs[:, 2:3].abs()

    score = (a1 + eps) / (a2 + a3 + eps)
    return score


# ─────────────────────────────────────────────────────────────────────────────
# 5. Multi-scale tubularity (Frangi-style scale fusion)
# ─────────────────────────────────────────────────────────────────────────────

def multiscale_tubularity(
    volume: torch.Tensor,
    sigmas: list[float] = (0.5, 1.0, 2.0, 4.0),
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute L_tube at multiple Gaussian scales and take the per-voxel maximum.

    Larger σ captures thicker neurites; smaller σ captures thin branches.

    Input : (B, 1, D, H, W)
    Output: (B, 1, D, H, W)
    """
    max_response = torch.zeros_like(volume)

    for sigma in sigmas:
        smoothed = smooth_3d(volume, sigma)
        H        = hessian_3d(smoothed)
        eigs     = symmetric_eig_3x3(H)
        score    = tubularity_score(eigs, eps=eps)
        max_response = torch.maximum(max_response, score)

    return max_response


# ─────────────────────────────────────────────────────────────────────────────
# 6. nn.Module wrapper — plug into any segmentation model
# ─────────────────────────────────────────────────────────────────────────────

class TubularityFilter(nn.Module):
    """
    Drop-in nn.Module that computes multi-scale tubularity maps.

    Usage in a segmentation model:
        self.tube = TubularityFilter(sigmas=[0.5, 1.0, 2.0])

        # In forward():
        tube_map = self.tube(raw_volume)        # (B, 1, D, H, W)
        x = torch.cat([raw_volume, tube_map], dim=1)  # append as channel
    """

    def __init__(
        self,
        sigmas: list[float] = (0.5, 1.0, 2.0, 4.0),
        eps: float = 1e-6,
        normalise: bool = True,
    ) -> None:
        super().__init__()
        self.sigmas    = list(sigmas)
        self.eps       = eps
        self.normalise = normalise

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, 1, D, H, W) — raw fluorescence / grayscale volume

        Returns:
            (B, 1, D, H, W) — tubularity map, optionally normalised to [0, 1]
        """
        score = multiscale_tubularity(volume, self.sigmas, self.eps)

        if self.normalise:
            # Min-max normalise per sample to [0, 1]
            B = score.shape[0]
            flat  = score.view(B, -1)
            mn    = flat.min(dim=1).values.view(B, 1, 1, 1, 1)
            mx    = flat.max(dim=1).values.view(B, 1, 1, 1, 1)
            score = (score - mn) / (mx - mn + self.eps)

        return score

    def extra_repr(self) -> str:
        return f"sigmas={self.sigmas}, eps={self.eps}, normalise={self.normalise}"
