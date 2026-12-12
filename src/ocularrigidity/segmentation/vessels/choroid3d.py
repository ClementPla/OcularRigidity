"""3D choroid vessels of an OCTA volume: vesselness, lumen, centerlines and directions.

Computed in the frame flattened on the BM and binned in depth, ``(T, Zb, W)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
    median_filter,
)
from skimage.filters import apply_hysteresis_threshold, sato
from skimage.morphology import disk, remove_small_objects, skeletonize

from ocularrigidity.consts import AXIAL_PIXEL_SIZE_MM

__all__ = [
    "ChoroidVesselnessConfig",
    "ChoroidVesselness",
    "choroid_vesselness",
    "choroid_vessel_lumen",
    "niblack_score",
    "grow_from_seeds",
    "shadow_mask",
    "inpaint_columns",
    "flatten_on_boundary",
    "dark_tube_response",
    "vessel_mask",
    "centerlines",
]


@dataclass
class ChoroidVesselnessConfig:
    # Spacing of the native volume (mm): between B-scans and between A-scans.
    # The depth spacing is AXIAL_PIXEL_SIZE_MM times depth_bin.
    bscan_spacing_mm: float = 0.012
    ascan_spacing_mm: float = 0.012
    depth_bin: int = 2
    # Depth kept below the BM, in native pixels.
    max_depth: int = 300
    # Hessian scales in A-scan pixels; the other axes get the same size in mm.
    sigmas: tuple[float, ...] = (3.0, 4.5, 6.0)
    # Weight of amplitude vs flow in the fused signal (flow gets 1 - w).
    amplitude_weight: float = 0.75
    # Retinal slab for the flow MIP, native pixels relative to the BM.
    retina_range: tuple[int, int] = (-200, -15)
    shadow_sigmas: tuple[float, ...] = (1.5, 2.5, 4.0)
    shadow_k: float = 1.5
    # Shadows are a little wider than the lumen that casts them (A-scan px).
    shadow_dilation: int = 1
    # Scale (A-scan px) of the fallback fill where a shadow has no usable edge.
    inpaint_sigma: float = 6.0
    # Vessels: hysteresis on the response's local z-score.
    zscore_window_um: tuple[float, float, float] = (300.0, 60.0, 300.0)
    zscore_low: float = 1.0
    zscore_high: float = 2.5
    # Lumen (choroid_vessel_lumen): the vessels above are cores, grown into the choroid voxels darker
    # than their local mean - lumen_k * local SD (Niblack on the fused signal, smoothed by
    # lumen_smooth_um, window lumen_window_um across and half of it in depth), connected to a core
    # and at most lumen_max_um from it.
    lumen_k: float = 0.25
    lumen_max_um: float = 100.0
    lumen_smooth_um: float = 12.0
    lumen_window_um: float = 250.0
    device: str = "cuda"

    @property
    def spacing_mm(self) -> tuple[float, float, float]:
        """Voxel size (mm) of the (T, Zb, W) frame."""
        return (
            self.bscan_spacing_mm,
            self.depth_bin * AXIAL_PIXEL_SIZE_MM,
            self.ascan_spacing_mm,
        )

    @property
    def sigma_scale(self) -> tuple[float, float, float]:
        """Per-axis factor on ``sigmas`` so that a scale covers the same mm on every axis."""
        return tuple(self.ascan_spacing_mm / s for s in self.spacing_mm)


@dataclass
class ChoroidVesselness:
    """Everything in the flattened, binned frame ``(T, Zb, W)``."""

    response: np.ndarray  # (T, Zb, W) float32, dark-tube response
    direction: np.ndarray  # (T, Zb, W, 3) float32, unit vessel axis in mm, 0 off the vessels
    vessels: np.ndarray  # (T, Zb, W) bool, vessel voxels
    centerline: np.ndarray  # (T, Zb, W) bool, one-voxel vessel centerlines
    fused: np.ndarray  # (T, Zb, W) float32, the signal the Hessian saw
    choroid: np.ndarray  # (T, Zb, W) bool, voxels between BM and CSI
    shadow: np.ndarray  # (T, W) bool, inpainted columns
    bm: np.ndarray  # (T, W) float, flattening boundary in native pixels
    depth_bin: int
    config: ChoroidVesselnessConfig = field(repr=False, default=None)
    # (T, Zb, W) bool, the vesselness vessels when ``vessels`` is their grown lumen
    # (choroid_vessel_lumen); None otherwise.
    cores: np.ndarray | None = field(repr=False, default=None)

    def native_rows(self) -> tuple[int, int]:
        """``[first, stop)`` native rows that the frame covers, over the whole volume."""
        depth = self.response.shape[1] * self.depth_bin
        return int(np.floor(self.bm.min())), int(np.ceil(self.bm.max())) + depth + 1

    def to_native(self, volume: np.ndarray, rows: tuple[int, int]) -> np.ndarray:
        """A ``(T, Zb, W, ...)`` array of this frame on native rows ``[first, stop)``.

        Returns ``(T, stop - first, W, ...)``; native row ``y`` takes depth bin
        ``floor((y - bm) / depth_bin)``, 0 outside the frame.
        """
        T, Zb, W = volume.shape[:3]
        y = np.arange(*rows)[:, None]
        out = np.zeros((T, len(y), W, *volume.shape[3:]), volume.dtype)
        for t in range(T):  # one B-scan at a time keeps the index arrays small
            k = np.floor((y - self.bm[t]) / self.depth_bin).astype(np.intp)
            r, w = np.nonzero((k >= 0) & (k < Zb))
            out[t, r, w] = volume[t, k[r, w], w]
        return out

    def centerline_to_native(self, rows: tuple[int, int]) -> np.ndarray:
        """The centerline on native rows ``[first, stop)``, one row per point (the bin centre)."""
        T, _, W = self.centerline.shape
        t, k, w = np.nonzero(self.centerline)
        y = np.rint(self.bm[t, w] + (k + 0.5) * self.depth_bin).astype(np.intp) - rows[0]
        out = np.zeros((T, rows[1] - rows[0], W), bool)
        ok = (y >= 0) & (y < out.shape[1])
        out[t[ok], y[ok], w[ok]] = True
        return out


def _fill_nan(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float).copy()
    m = np.isnan(b)
    if m.all():
        raise ValueError("boundary is entirely NaN")
    if m.any():
        flat = b.ravel()
        flat[m.ravel()] = np.interp(
            np.flatnonzero(m.ravel()), np.flatnonzero(~m.ravel()), flat[~m.ravel()]
        )
    return b


def flatten_on_boundary(
    volume: np.ndarray, boundary: np.ndarray, z_range: tuple[int, int]
) -> np.ndarray:
    """Resample ``(T, H, W)`` so that ``boundary`` (T, W) is a flat row."""
    T, H, W = volume.shape
    z = np.arange(*z_range)
    idx = np.clip(np.rint(boundary[:, None, :] + z[None, :, None]), 0, H - 1)
    return np.take_along_axis(np.asarray(volume), idx.astype(np.intp), axis=1)


def _bin_depth(v: np.ndarray, b: int) -> np.ndarray:
    T, Z, W = v.shape
    Z = Z // b * b
    return v[:, :Z].reshape(T, Z // b, b, W).mean(axis=2, dtype=np.float32)


def _normalise(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """log of ``v`` over its per-(B-scan, depth) median on ``valid`` voxels."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows, handled below
        med = np.nanmedian(np.where(valid, v, np.nan), axis=2, keepdims=True)
    # Rows with no valid voxel lie entirely outside the choroid
    med = np.where(np.isfinite(med) & (med > 0), med, 1.0)
    # The offset keeps the zero-valued voxels finite.
    return np.log(v / med + 0.05).astype(np.float32)


def shadow_mask(
    flow_enface: np.ndarray,
    sigmas: tuple[float, ...] = (1.5, 2.5, 4.0),
    k: float = 1.5,
    dilation: int = 1,
    min_size: int = 50,
) -> np.ndarray:
    """``(T, W)`` columns under retinal vessels, from the retinal flow MIP."""
    e = np.log1p(np.asarray(flow_enface, dtype=np.float32))
    e -= np.median(e, axis=1, keepdims=True)
    ridge = sato(e, sigmas=sigmas, black_ridges=False)
    med = np.median(ridge)
    mad = 1.4826 * np.median(np.abs(ridge - med))
    m = remove_small_objects(ridge > med + k * mad, min_size=min_size)
    return binary_dilation(m, disk(dilation)) if dilation else m


def _fill_smooth(
    v: np.ndarray,
    target: np.ndarray,
    donor: np.ndarray,
    sigma: float,
    t_scale: float,
    min_support: float = 0.05,
    levels: int = 4,
) -> np.ndarray:
    """Normalised convolution of the donors within each depth slice, widened where support is thin."""
    out = v.copy()
    todo = target.copy()
    wt = donor.astype(np.float32)
    vw = np.where(donor, v, 0).astype(np.float32)
    s = sigma
    for level in range(levels):
        if not todo.any():
            break
        sig = (s * t_scale, 0, s)
        num = gaussian_filter(vw, sigma=sig)
        den = gaussian_filter(wt, sigma=sig)
        # Wide shadows: leave their centre to the next, wider level.
        ok = todo & (den > (min_support if level < levels - 1 else 1e-6))
        out[ok] = num[ok] / den[ok]
        todo &= ~ok
        s *= 2
    return out


def inpaint_columns(
    v: np.ndarray,
    hole: np.ndarray,
    valid: np.ndarray,
    sigma: float = 6.0,
    t_scale: float = 1.0,
    bank_sigma: float = 1.0,
    max_width: int = 100,
) -> np.ndarray:
    """Fill ``hole`` (T, W) at every depth of ``v`` (T, Z, W), straight across the shadow.

    Each hole pixel takes the line through its nearest unshadowed pixel (the
    near edge) and follows it through the shadow to the far edge; every depth
    is then filled linearly between the two edges, so a vessel entering on one
    side and leaving on the other is drawn through. Voxels with no usable edge
    at their depth (outside the choroid there) get a smooth fill of scale
    ``sigma``. Sizes are in W pixels; the T spacing is ``1 / t_scale`` of them.
    """
    T, Z, W = v.shape
    donor = valid & ~hole[:, None, :]
    out = v.copy()
    ht, hw = np.nonzero(hole)
    if not ht.size:
        return out

    # Near edge, with distances in W pixels
    d_near, (nt, nw) = distance_transform_edt(
        hole, sampling=(1 / t_scale, 1), return_indices=True
    )
    d1 = d_near[ht, hw]
    q1t, q1w = nt[ht, hw], nw[ht, hw]

    # Far edge: march away from the near edge until leaving the shadow
    ut, uw = (ht - q1t).astype(float), (hw - q1w).astype(float)
    n = np.hypot(ut, uw)
    ut, uw = ut / n, uw / n
    q2t, q2w = np.full(ht.size, -1), np.full(ht.size, -1)
    active = np.ones(ht.size, bool)
    for k in range(1, 2 * max_width + 1):
        idx = np.flatnonzero(active)
        if not idx.size:
            break
        pt = np.rint(ht[idx] + 0.5 * k * ut[idx]).astype(np.intp)
        pw = np.rint(hw[idx] + 0.5 * k * uw[idx]).astype(np.intp)
        inb = (pt >= 0) & (pt < T) & (pw >= 0) & (pw < W)
        active[idx[~inb]] = False  # shadow runs off the scan: one edge only
        idx, pt, pw = idx[inb], pt[inb], pw[inb]
        found = ~hole[pt, pw]
        q2t[idx[found]], q2w[idx[found]] = pt[found], pw[found]
        active[idx[found]] = False
    has_far = q2t >= 0
    d2 = np.hypot((q2t - ht) / t_scale, q2w - hw)

    # Edge values, lightly denoised within each depth slice over donors only
    sig = (bank_sigma * t_scale, 0, bank_sigma)
    num = gaussian_filter(np.where(donor, v, 0).astype(np.float32), sigma=sig)
    den = gaussian_filter(donor.astype(np.float32), sigma=sig)
    bank = num / np.maximum(den, 1e-6)

    a, ok_a = bank[q1t, :, q1w], donor[q1t, :, q1w]  # (n, Z)
    q2t_c, q2w_c = np.where(has_far, q2t, q1t), np.where(has_far, q2w, q1w)
    b = bank[q2t_c, :, q2w_c]
    ok_b = donor[q2t_c, :, q2w_c] & has_far[:, None]
    wa, wb = d2[:, None] * ok_a, d1[:, None] * ok_b  # nearer edge weighs more
    tot = wa + wb
    fill = (wa * a + wb * b) / np.maximum(tot, 1e-6)

    target = valid[ht, :, hw]
    done = target & (tot > 0)
    vals = out[ht, :, hw]
    vals[done] = fill[done]
    out[ht, :, hw] = vals

    rest = np.zeros_like(valid)
    rest[ht, :, hw] = target & ~done
    if rest.any():
        out = np.where(rest, _fill_smooth(v, rest, donor, sigma, t_scale), out)
    return out


def _eigvalsh3(H: torch.Tensor) -> torch.Tensor:
    """Closed-form eigenvalues of symmetric 3x3 matrices, ascending."""
    a, b, c = H[..., 0, 0], H[..., 1, 1], H[..., 2, 2]
    d, e, f = H[..., 0, 1], H[..., 1, 2], H[..., 0, 2]
    q = (a + b + c) / 3
    p = torch.sqrt(
        ((a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * (d * d + e * e + f * f)) / 6
    ).clamp_min(1e-12)
    B11, B22, B33 = (a - q) / p, (b - q) / p, (c - q) / p
    B12, B23, B13 = d / p, e / p, f / p
    det = (
        B11 * (B22 * B33 - B23 * B23)
        - B12 * (B12 * B33 - B23 * B13)
        + B13 * (B12 * B23 - B22 * B13)
    )
    phi = torch.acos((det / 2).clamp(-1, 1)) / 3
    l_max = q + 2 * p * torch.cos(phi)
    l_min = q + 2 * p * torch.cos(phi + 2 * torch.pi / 3)
    return torch.stack([l_min, 3 * q - l_max - l_min, l_max], dim=-1)


def _eigvec3(H: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Unit eigenvector of symmetric 3x3 ``H`` for eigenvalue ``lam`` (sign arbitrary)."""
    M = H - lam[..., None, None] * torch.eye(3, device=H.device, dtype=H.dtype)
    r0, r1, r2 = M.unbind(-2)
    # Orthogonal to every row: take the best-conditioned cross product
    c = torch.stack(
        [torch.linalg.cross(r0, r1), torch.linalg.cross(r0, r2), torch.linalg.cross(r1, r2)],
        -2,
    )
    n = c.norm(dim=-1)
    k = n.argmax(-1, keepdim=True)
    v = torch.gather(c, -2, k[..., None].expand(*k.shape, 3)).squeeze(-2)
    return v / torch.gather(n, -1, k).clamp_min(1e-12)


def dark_tube_response(
    volume: np.ndarray,
    sigmas: tuple[float, ...],
    device: str = "cuda",
    sigma_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    block: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Max over scales of a Frangi-like dark-tube measure, and the vessel axis at the best scale.

    Axis ``i`` is smoothed with ``sigma * sigma_scale[i]`` and each Hessian
    entry ``H_ij`` is normalised by ``sigma_i * sigma_j``: the same as running
    the isotropic filter on a volume resampled to cubic voxels. The axis is
    the eigenvector of the smallest-magnitude eigenvalue, ``(T, Z, W, 3)``,
    in that cubic-voxel frame (sign arbitrary).

    Runs ``block`` B-scans at a time, each with a margin as wide as the
    largest kernel along T, which bounds the GPU memory and gives the same
    result as the whole volume at once.
    """
    T = volume.shape[0]
    halo = int(3 * max(sigmas) * sigma_scale[0] + 1)
    response = np.empty(volume.shape, np.float32)
    direction = np.empty((*volume.shape, 3), np.float32)
    for s in range(0, T, block):
        e = min(s + block, T)
        a, b = max(s - halo, 0), min(e + halo, T)
        r, d = _dark_tube_block(volume[a:b], sigmas, device, sigma_scale)
        response[s:e], direction[s:e] = r[s - a : e - a], d[s - a : e - a]
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return response, direction


@torch.no_grad()
def _dark_tube_block(
    volume: np.ndarray,
    sigmas: tuple[float, ...],
    device: str,
    sigma_scale: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """``dark_tube_response`` of one block, on ``device``."""
    v = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(device)
    v = v[None, None]
    best = torch.zeros(volume.shape, device=device)
    direction = torch.zeros((*volume.shape, 3), device=device)

    def gaussian_derivatives(s):
        r = int(3 * s + 1)
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        g0 = torch.exp(-(x**2) / (2 * s * s))
        g0 /= g0.sum()
        g1 = -x / (s * s) * g0
        g2 = (x**2 / s**4 - 1 / (s * s)) * g0
        return g0, g1, g2

    def conv(k0, k1, k2):
        out = v
        for axis, k in enumerate((k0, k1, k2)):
            shape = [1, 1, 1, 1, 1]
            shape[2 + axis] = -1
            r = (k.numel() - 1) // 2
            pad = [0] * 6
            pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
            out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape))
        return out[0, 0]

    for s in sigmas:
        sx, sy, sz = (s * k for k in sigma_scale)
        (x0, x1, x2), (y0, y1, y2), (z0, z1, z2) = map(
            gaussian_derivatives, (sx, sy, sz)
        )
        hxx = conv(x2, y0, z0) * (sx * sx)
        hyy = conv(x0, y2, z0) * (sy * sy)
        hzz = conv(x0, y0, z2) * (sz * sz)
        hxy = conv(x1, y1, z0) * (sx * sy)
        hxz = conv(x1, y0, z1) * (sx * sz)
        hyz = conv(x0, y1, z1) * (sy * sz)
        H = torch.stack(
            [
                torch.stack([hxx, hxy, hxz], -1),
                torch.stack([hxy, hyy, hyz], -1),
                torch.stack([hxz, hyz, hzz], -1),
            ],
            -2,
        )
        del hxx, hyy, hzz, hxy, hxz, hyz

        lam = _eigvalsh3(H)
        lam = torch.gather(lam, -1, lam.abs().argsort(-1))
        e1, e2, e3 = lam.unbind(-1)
        tube = (e2 > 0) & (e3 > 0)
        resp = torch.sqrt((e2 * e3).clamp_min(0)) * torch.exp(
            -(e1**2) / (2 * (0.5 * e2).clamp_min(1e-3) ** 2)
        )
        resp = torch.where(tube, resp, torch.zeros_like(resp))
        better = resp > best
        direction[better] = _eigvec3(H[better], e1[better])
        best = torch.maximum(best, resp)
        del H, lam, e1, e2, e3, resp, better

    return best.cpu().numpy(), direction.cpu().numpy()


def vessel_mask(
    response: np.ndarray,
    valid: np.ndarray,
    spacing_mm: tuple[float, float, float],
    window_um: tuple[float, float, float] = (300.0, 60.0, 300.0),
    low: float = 1.0,
    high: float = 2.5,
) -> np.ndarray:
    """Vessel voxels: hysteresis on the local z-score of the response.

    The z-score is the response over its local mean and spread on ``valid``
    voxels (Gaussian window, sigma ``window_um``), which evens out the
    attenuation with depth. Keep the window well above the largest vessel.
    """
    sigma = tuple(s / (d * 1e3) for s, d in zip(window_um, spacing_mm))
    wt = valid.astype(np.float32)
    r = np.where(valid, response, 0).astype(np.float32)
    den = np.maximum(gaussian_filter(wt, sigma), 1e-6)
    mu = gaussian_filter(r, sigma) / den
    var = gaussian_filter(r * r, sigma) / den - mu * mu
    del r, wt, den
    z = np.where(valid, (response - mu) / np.sqrt(np.maximum(var, 1e-12)), 0)
    del mu, var
    return apply_hysteresis_threshold(z, low, high) & valid


def _perpendicular_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to each unit row of ``d`` and to each other."""
    ref = np.zeros_like(d)
    ref[np.arange(len(d)), np.abs(d).argmin(1)] = 1.0  # least aligned axis
    a = np.cross(d, ref)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, np.cross(d, a)


def centerlines(
    response: np.ndarray,
    direction: np.ndarray,
    vessels: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> np.ndarray:
    """One-voxel vessel centerlines: the ridge of the response across each vessel.

    A vessel voxel is on the ridge when its response is at least that of its
    neighbours one A-scan pixel away in the plane orthogonal to the vessel
    axis (8 directions). The ridge is then thinned to one voxel. ``direction``
    is the unit axis in mm, as in ``ChoroidVesselness.direction``.
    """
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    idx = np.flatnonzero(vessels)
    if not idx.size:
        return np.zeros(vessels.shape, bool)
    p = np.stack(np.unravel_index(idx, vessels.shape), 1).astype(np.float64)
    d = direction.reshape(-1, 3)[idx].astype(np.float64)
    a, b = _perpendicular_basis(d)

    r0 = response.ravel()[idx]
    on_ridge = np.ones(idx.size, bool)
    step = spacing[2] / spacing  # one A-scan pixel, in voxels of each axis
    for ang in np.deg2rad([0, 45, 90, 135]):
        u = (np.cos(ang) * a + np.sin(ang) * b) * step
        for sign in (1, -1):
            q = (p + sign * u).T
            on_ridge &= r0 >= map_coordinates(response, q, order=1, mode="nearest")

    ridge = np.zeros(vessels.shape, bool)
    ridge.ravel()[idx[on_ridge]] = True
    # Close one-voxel gaps of the ridge, then thin it back
    ridge = binary_dilation(ridge, np.ones((3, 3, 3), bool)) & vessels
    return skeletonize(ridge).astype(bool)


def choroid_vesselness(
    amplitude: np.ndarray,
    flow: np.ndarray,
    bm: np.ndarray,
    csi: np.ndarray,
    config: ChoroidVesselnessConfig | None = None,
) -> ChoroidVesselness:
    """Vesselness, vessels, centerlines and vessel axes of the choroid of one volume.

    ``amplitude`` and ``flow`` are ``(T, H, W)``: B-scans, depth, A-scans.
    ``bm`` and ``csi`` are ``(T, W)`` boundaries in native pixels.
    """
    cfg = config or ChoroidVesselnessConfig()
    b = cfg.depth_bin
    spacing = cfg.spacing_mm
    scale = cfg.sigma_scale

    bm = _fill_nan(bm)
    csi = _fill_nan(csi)
    # The mask's boundary jitters by a pixel or two per A-scan
    bm_s = gaussian_filter(median_filter(bm, size=(3, 9)), sigma=(1, 3))
    thickness = gaussian_filter(csi - bm, sigma=2)

    Zb = cfg.max_depth // b
    zb = (np.arange(Zb) + 0.5) * b
    choroid = zb[None, :, None] < thickness[:, None, :]

    retina = flatten_on_boundary(flow, bm_s, cfg.retina_range)
    shadow = shadow_mask(
        retina.max(axis=1),
        sigmas=cfg.shadow_sigmas,
        k=cfg.shadow_k,
        dilation=cfg.shadow_dilation,
    )
    del retina
    valid = choroid & ~shadow[:, None, :]

    def prep(vol):
        flat = flatten_on_boundary(vol, bm_s, (0, cfg.max_depth))
        v = _normalise(_bin_depth(flat.astype(np.float32), b), valid)
        v = inpaint_columns(v, shadow, choroid, cfg.inpaint_sigma, t_scale=scale[0])
        return (v - v[valid].mean()) / v[valid].std()

    w = cfg.amplitude_weight
    fused = w * prep(amplitude) + (1 - w) * prep(flow)
    fused[~choroid] = 0.0

    response, direction = dark_tube_response(fused, cfg.sigmas, cfg.device, scale)
    response[~choroid] = 0.0

    vessels = vessel_mask(
        response,
        choroid,
        spacing,
        cfg.zscore_window_um,
        cfg.zscore_low,
        cfg.zscore_high,
    )
    # The Hessian frame has cubic voxels (one A-scan pixel on every axis), so
    # its eigenvectors are already unit directions in mm.
    direction[~vessels] = 0.0
    centerline = centerlines(response, direction, vessels, spacing)

    return ChoroidVesselness(
        response=response.astype(np.float32),
        direction=direction.astype(np.float32),
        vessels=vessels,
        centerline=centerline,
        fused=fused.astype(np.float32),
        choroid=choroid,
        shadow=shadow,
        bm=bm_s,
        depth_bin=b,
        config=cfg,
    )


def niblack_score(
    signal: np.ndarray,
    valid: np.ndarray,
    spacing_mm: tuple[float, float, float],
    smooth_um: float = 12.0,
    window_um: float = 250.0,
) -> np.ndarray:
    """``(smoothed signal - local mean) / local SD`` on ``valid`` voxels, +inf elsewhere.

    The signal is smoothed by ``smooth_um``; the local statistics are over ``valid`` only, in a
    Gaussian window of ``window_um`` across and half of it in depth (axis 1), where the attenuation
    changes faster. Dark voxels (Niblack, ``k``) are those below ``-k``.
    """

    def vox(um, factors=(1.0, 1.0, 1.0)):
        return tuple(um * f / (s * 1e3) for s, f in zip(spacing_mm, factors))

    sm = gaussian_filter(signal.astype(np.float32), vox(smooth_um))
    wt = valid.astype(np.float32)
    win = vox(window_um, (1.0, 0.5, 1.0))
    den = np.maximum(gaussian_filter(wt, win), 1e-6)
    mu = gaussian_filter(sm * wt, win) / den
    sd = np.sqrt(np.maximum(gaussian_filter(sm * sm * wt, win) / den - mu**2, 0))
    return np.where(valid, (sm - mu) / np.maximum(sd, 1e-6), np.inf).astype(np.float32)


def grow_from_seeds(
    seeds: np.ndarray,
    candidates: np.ndarray,
    spacing_mm: tuple[float, float, float],
    max_um: float,
    seed_distance: np.ndarray | None = None,
) -> np.ndarray:
    """``seeds`` plus the ``candidates`` within ``max_um`` of a seed and connected to one through
    such voxels (6-connectivity).

    The distance bound stops the growth from running through the whole choroid, where the dark
    voxels form one network. ``seed_distance`` (mm, from ``distance_transform_edt(~seeds)``) can be
    given to reuse it over several settings.
    """
    if seed_distance is None:
        seed_distance = distance_transform_edt(~seeds, sampling=spacing_mm)
    lab, _ = label((candidates & (seed_distance <= max_um * 1e-3)) | seeds)
    hit = np.unique(lab[seeds])
    return np.isin(lab, hit[hit > 0])


def choroid_vessel_lumen(
    amplitude: np.ndarray,
    flow: np.ndarray,
    bm: np.ndarray,
    csi: np.ndarray,
    config: ChoroidVesselnessConfig | None = None,
) -> ChoroidVesselness:
    """:func:`choroid_vesselness`, with its vessels grown from their cores to the lumen.

    The dark-tube response peaks on the vessel axis and falls to zero before the wall, and packed
    lumens fail the tube test: its vessels are cores (~15% of the choroid). They are grown into the
    dark choroid voxels around them (``lumen_*`` of the config): ``vessels`` is the lumen,
    ``cores`` the vesselness vessels. Each grown voxel takes the direction of its nearest core
    voxel; the centerlines stay those of the cores.
    """
    vs = choroid_vesselness(amplitude, flow, bm, csi, config)
    cfg, spacing = vs.config, vs.config.spacing_mm
    dark = niblack_score(vs.fused, vs.choroid, spacing, cfg.lumen_smooth_um, cfg.lumen_window_um) < -cfg.lumen_k
    dist, nearest = distance_transform_edt(~vs.vessels, sampling=spacing, return_indices=True)
    lumen = grow_from_seeds(vs.vessels, dark, spacing, cfg.lumen_max_um, seed_distance=dist) & vs.choroid
    del dark, dist
    direction = vs.direction[nearest[0], nearest[1], nearest[2]]
    direction[~lumen] = 0.0
    return replace(vs, vessels=lumen, direction=direction, cores=vs.vessels)
