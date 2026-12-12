from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from numba import njit
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from ocularrigidity.consts import AXIAL_PIXEL_SIZE_MM
from ocularrigidity.data.io import load_octa
from ocularrigidity.multiloc_videos.multiloc import AcquisitionFormat
from ocularrigidity.scripts.segmentation.choroid_vesselness import process
from ocularrigidity.segmentation.postprocess.interfaces import (
    clean_boundaries,
    extract_boundaries_fast,
)
from ocularrigidity.segmentation.vessels.choroid3d import _fill_nan, flatten_on_boundary

SCAN_MM = 6.0
# Rows around the BM compared between the multiloc B-scans and the volume (retina + choroid),
# every DEPTH_STEP rows.
SLAB = (-160, 160)
DEPTH_STEP = 2
# Depth below the BM kept for the vessel features (native rows), as in ChoroidVesselnessConfig.
VESSEL_DEPTH = 300
# Multiloc columns dropped at each edge: the boundary tracking slides along the boundary there.
EDGE_PX = 60
# A volume is ONH-centred when this fraction of its central 1 mm disc has no choroid.
ONH_EMPTY_FRAC = 0.15
# Fundus match of an acquisition to a volume: trusted when the best volume scores at least
# FUNDUS_MIN_SCORE and beats the second by FUNDUS_MIN_MARGIN. The same eye's SLO images score
# 0.4-0.8, other locations about 0.1; over- or under-exposed fundi stay below.
FUNDUS_MIN_SCORE = 0.3
FUNDUS_MIN_MARGIN = 0.15
# Over the optic disc there is no choroid, hence no BM: the segmented boundary is missing (multiloc)
# or dives into the cup (volume). There, and this many A-scans around it (where the boundary already
# bends in), the BM is bridged straight across from the rims, so the flattened images show the disc.
DISC_MARGIN_PX = 12
# The disc is found as the columns where the BM leaves a smooth (quadratic) curve fitted to the
# B-scan's BM by more than this many rows (~30 um): the dive into the cup, and spurious jumps.
BM_OUTLIER_ROWS = 15
# Rows around the BM (native, negative above) averaged for the en face RPE map.
RPE_BAND = (-40, 10)
# Radial (ONH) acquisitions are centred on the optic disc: their pattern centre is searched within
# this distance of the disc centre found in the volume.
DISC_CENTRE_TOL_MM = 0.3
# Version of flat_amplitude.npz: files without it were flattened on the unbridged BM and are redone.
FLAT_VERSION = 2
# Placement on the retinal vessel shadows: the RPE band projected along depth, band-passed between
# SHADOW_SMOOTH_MM (speckle) and SHADOW_HP_MM (illumination, choroid). The coarse search uses
# SHADOW_COARSE_MM, wide enough that its grid step cannot jump over a vessel's correlation peak.
SHADOW_SMOOTH_MM = 0.015
SHADOW_COARSE_MM = 0.05
SHADOW_HP_MM = 0.2
# Per-position refinement after the shared placement: shift of each line within this box (mm).
POSITION_TOL_MM = 0.15
POSITION_STEP_MM = 0.01


# (polynomial degree, tolerance in units of BM_OUTLIER_ROWS) of the successive fits: quadratic
# while the tolerance is loose (it can't bend into the dive or a spurious strip of mask, so they
# are dropped first), then degree 4 to follow the BM's own shape at the tight tolerance.
_BM_FIT_SCHEDULE = ((2, 16), (2, 8), (2, 4), (2, 2), (4, 2), (4, 1), (4, 1), (4, 1))


def bm_outliers(bm: np.ndarray, thr: float = BM_OUTLIER_ROWS) -> np.ndarray:
    """``(..., W)`` bool: columns whose BM is NaN or more than ``thr`` rows away from a smooth
    curve fitted to the rest of its row (``_BM_FIT_SCHEDULE``): the dive into the optic cup, and
    spurious jumps of the segmented boundary."""
    bm = np.asarray(bm, dtype=np.float64)
    rows = bm.reshape(-1, bm.shape[-1])
    out = ~np.isfinite(rows)
    x = np.linspace(-1, 1, rows.shape[1])
    for i, row in enumerate(rows):
        finite = np.isfinite(row)
        keep = finite.copy()
        for deg, f in _BM_FIT_SCHEDULE:
            if keep.sum() < 4 * (deg + 1):
                break
            fit = np.polyval(np.polyfit(x[keep], row[keep], deg), x)
            new = finite & (np.abs(row - fit) <= f * thr)
            if new.sum() < 4 * (deg + 1):
                break
            keep = new
        out[i] = ~keep
    return out.reshape(bm.shape)


def bridge_bm(bm: np.ndarray, gap: np.ndarray, margin: int = DISC_MARGIN_PX) -> np.ndarray:
    """``bm`` ``(..., W)`` with the gaps (``gap``, same shape, e.g. no choroid), widened by
    ``margin`` columns, linearly interpolated along W between the rims. Gaps that reach the edge
    of the B-scan are left as they were; so are rows with fewer than two columns left."""
    from scipy.ndimage import binary_dilation

    bm = np.array(bm, dtype=np.float32, copy=True)
    flat_bm, flat_gap = bm.reshape(-1, bm.shape[-1]), np.asarray(gap).reshape(-1, bm.shape[-1])
    x = np.arange(bm.shape[-1])
    for row, g in zip(flat_bm, flat_gap):
        if margin > 0 and g.any():
            g = binary_dilation(g, np.ones(2 * margin + 1, bool))
        keep = ~g & np.isfinite(row)
        if keep.sum() < 2:
            continue
        inside = (x > x[keep][0]) & (x < x[keep][-1]) & ~keep  # interior gaps only
        row[inside] = np.interp(x[inside], x[keep], row[keep])
    return bm


# ------------------------------------------------------------------------------------------------
# Folder names
# ------------------------------------------------------------------------------------------------
def laterality(name: str) -> str:
    return "OD" if name.endswith("_OD") else "OS"


def acquisition_format(name: str) -> AcquisitionFormat | None:
    """Format of a multiloc folder from its table tag; None for an Angio or a Default-table scan."""
    m = re.search(r"\((macula8|onh8)_6mm(_slow2)?\)", name)
    if m is None or "MultiRep" not in name:
        return None
    return {
        (False, False): AcquisitionFormat.PARALLEL_8,
        (True, False): AcquisitionFormat.RADIAL_8,
        (False, True): AcquisitionFormat.PARALLEL_8_SLOW,
        (True, True): AcquisitionFormat.RADIAL_8_SLOW,
    }[(m[1] == "onh8", m[2] is not None)]


# ------------------------------------------------------------------------------------------------
# 1. Volumes
# ------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------
# Fundus: which volume an acquisition was taken in
# ------------------------------------------------------------------------------------------------
def fundus_image(scan: Path) -> np.ndarray:
    """The SLO image of a PLEX export's ``Fundus.bmp``, uint8, cropped out of its black canvas,
    with the scan pattern still drawn on it (for looking at it).

    Every export shows the SLO image centred on its scan, at a zoom that depends on the scan type
    (multiloc fundi are displayed smaller than Angio ones), inside a black canvas, with the scan
    pattern (bright lines) and the fixation cross (black) drawn over it.
    """
    import cv2
    from PIL import Image

    # Pillow, not cv2.imread: once torch is imported, OpenCV's image decoding can fail on a
    # zlib clash ("libpng error: bad parameters to zlib") and return None.
    with Image.open(Path(scan) / "Fundus.bmp") as im:
        g = np.asarray(im.convert("L"))
    # The SLO image is the largest non-black blob; the opening removes the thin canvas frame
    body = cv2.morphologyEx((g > 8).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(body)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    return g[y : y + h, x : x + w].copy()


def read_fundus(scan: Path, size: int = 256) -> np.ndarray:
    """:func:`fundus_image` with the overlays inpainted, resized to float32 ``(size, size)`` (which
    undoes the zoom difference between scan types), for matching."""

    crop = fundus_image(scan)
    overlay = cv2.dilate(((crop >= 180) | (crop <= 8)).astype(np.uint8), np.ones((5, 5), np.uint8))
    crop = cv2.inpaint(crop, overlay, 5, cv2.INPAINT_TELEA)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def fundus_score(volume_fundus: np.ndarray, acq_fundus: np.ndarray, margin: float = 0.15) -> float:
    """NCC of the vessels of two fundi: the centre of ``acq_fundus`` (``margin`` cut on each side)
    at its best shift inside ``volume_fundus``. High-passed, so vessels and the disc count, not
    the illumination."""
    import cv2

    def vessels(img):
        hp = img - cv2.GaussianBlur(img, (0, 0), 8)
        return cv2.GaussianBlur(hp, (0, 0), 1.0)

    a, b = vessels(volume_fundus), vessels(acq_fundus)
    m = int(b.shape[0] * margin)
    return float(cv2.matchTemplate(a, b[m:-m, m:-m], cv2.TM_CCOEFF_NORMED).max())


def match_fundus(acq_scan: Path, volume_scans) -> dict[str, float]:
    """Fundus score of an acquisition against each volume, by volume folder name."""
    f = read_fundus(acq_scan)
    return {Path(v).name: fundus_score(read_fundus(v), f) for v in volume_scans}


def fundus_volume(scores: dict[str, float]) -> str | None:
    """The volume the fundus match points to, or None when it is not decisive (a bad fundus)."""
    if not scores:
        return None
    ranked = sorted(scores.values(), reverse=True)
    best = max(scores, key=scores.get)
    second = ranked[1] if len(ranked) > 1 else 0.0
    if ranked[0] >= FUNDUS_MIN_SCORE and ranked[0] - second >= FUNDUS_MIN_MARGIN:
        return best
    return None


def extract_volume(volume: Path, out: Path, seg_model, reg_model, device: str = "cuda", overwrite: bool = False):
    """``vesselness.npz`` and ``flat_amplitude.npz`` of the Angio folder ``volume``, in folder ``out``.

    Files already there are kept unless ``overwrite``.
    """


    out.mkdir(parents=True, exist_ok=True)
    vpath, fpath = out / "vesselness.npz", out / "flat_amplitude.npz"
    if overwrite or not vpath.exists():
        try:
            process(volume, vpath, SCAN_MM, seg_model, reg_model, device)
        finally:
            torch.cuda.empty_cache()
    if overwrite or not fpath.exists() or _flat_version(fpath) < FLAT_VERSION:
        with np.load(vpath) as z:
            bm, dy = z["bm"], z["dy"]
            no_choroid = ~z["choroid"].any(axis=1)  # (T, W): the optic disc
        amp, _, _ = load_octa(volume)
        amp = np.ascontiguousarray(np.array(amp).transpose(0, 2, 1))  # (B-scans, depth, A-scans)
        ok = np.isfinite(dy)
        bm = bridge_bm(bm, no_choroid | bm_outliers(bm))
        # registered row y is source row y + dy[t]
        src = _fill_nan(bm[ok] + dy[ok, None])
        z = np.arange(*SLAB, DEPTH_STEP)
        flat = np.full((len(amp), amp.shape[2], len(z)), np.nan, np.float32)  # (T, W, Zs)
        flat[ok] = flatten_on_boundary(amp[ok], src, SLAB)[:, ::DEPTH_STEP].transpose(0, 2, 1)
        tmp = fpath.with_name(fpath.name + ".tmp.npz")
        np.savez_compressed(tmp, flat=flat.astype(np.float16), version=FLAT_VERSION)
        tmp.replace(fpath)
    return vpath, fpath


def _flat_version(path: Path) -> int:
    with np.load(path) as z:
        return int(z["version"]) if "version" in z.files else 1


@dataclass
class Volume:
    """One Angio volume, below the BM: ``(B-scans T, depth Z, A-scans W)``."""

    path: Path
    flat: np.ndarray  # (T, W, Zs) float32 amplitude on SLAB around the BM, NaN on dropped B-scans
    vessels: np.ndarray  # (T, Z, W) bool
    choroid: np.ndarray  # (T, Z, W) bool
    valid: np.ndarray  # (T,) bool, B-scans kept by the vesselness
    spacing_mm: tuple[float, float, float]  # (T, Z, W)
    top: np.ndarray  # (T, W) BM as a row index in the rows stored in vesselness.npz
    depth: int  # rows kept below the BM

    # ``direction`` and ``calibre`` are slow to build and only the vessel features need them:
    # computed on first access.
    @cached_property
    def direction(self) -> np.ndarray:
        """(T, Z, W, 3) float16 unit vessel axis in mm along (T, Z, W), sign arbitrary."""
        with np.load(self.path / "vesselness.npz") as z:
            return _below_bm(z["direction"], self.top, self.depth)

    @cached_property
    def calibre(self) -> np.ndarray:
        """(T, Z, W) float16 diameter (mm) of the nearest centreline point, 0 off vessels: twice the
        distance to the vessel wall at that point."""
        with np.load(self.path / "vesselness.npz") as z:
            centre = _below_bm(z["centerline"], self.top, self.depth) & self.vessels
        edt = distance_transform_edt(self.vessels, sampling=self.spacing_mm).astype(np.float32)
        calibre = np.zeros(self.vessels.shape, np.float16)
        c, v = np.argwhere(centre), np.argwhere(self.vessels)
        if len(c) and len(v):
            _, nearest = cKDTree(c * self.spacing_mm).query(v * self.spacing_mm, workers=-1)
            calibre[tuple(v.T)] = 2 * edt[tuple(c[nearest].T)]
        return calibre

    @property
    def name(self) -> str:
        return self.path.name

    def empty_centre_frac(self, radius_mm: float = 1.0) -> float:
        """Fraction of the central disc without choroid: high on an ONH-centred volume."""
        T, _, W = self.choroid.shape
        y = ((np.arange(T) + 0.5) / T - 0.5) * SCAN_MM
        x = ((np.arange(W) + 0.5) / W - 0.5) * SCAN_MM
        disc = (np.hypot(y[:, None], x[None, :]) < radius_mm) & self.valid[:, None]
        return float((~self.choroid.any(1))[disc].mean())

    @property
    def is_onh(self) -> bool:
        return self.empty_centre_frac() > ONH_EMPTY_FRAC

    def rpe_map(self) -> np.ndarray:
        """(T, W) en face mean amplitude of the RPE band (``RPE_BAND`` rows around the BM)."""
        a, b = _rpe_band_rows()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # dropped (all-NaN) B-scans
            return np.nanmean(self.flat[..., a:b], axis=-1)

    def disc_centre(self, sigma_mm: float = 0.25, search_mm: float = 2.0) -> tuple[float, float]:
        """(x, y) mm of the optic disc centre: the darkest blob of the en face RPE map (no RPE over
        the disc, and the vessels converge on it), smoothed so thin vessels fade, within
        ``search_mm`` of the volume centre."""
        from scipy.ndimage import gaussian_filter, label

        rpe = self.rpe_map()
        rpe = np.where(np.isfinite(rpe), rpe, np.nanmedian(rpe))
        T, W = rpe.shape
        sm = gaussian_filter(rpe, (sigma_mm / SCAN_MM * T, sigma_mm / SCAN_MM * W))
        y = ((np.arange(T) + 0.5) / T - 0.5) * SCAN_MM
        x = ((np.arange(W) + 0.5) / W - 0.5) * SCAN_MM
        sm[np.hypot(y[:, None], x[None, :]) >= search_mm] = np.inf
        t, w = np.unravel_index(np.argmin(sm), sm.shape)
        # Centroid of the darkest 5% blob holding that minimum
        blobs, _ = label(sm <= np.percentile(sm[np.isfinite(sm)], 5))
        ts, ws = np.nonzero(blobs == blobs[t, w])
        return float(x[ws].mean()), float(y[ts].mean())

    def density_map(self) -> np.ndarray:
        """(T, W) fraction of the choroid that is vessel, NaN without choroid."""
        with np.errstate(invalid="ignore", divide="ignore"):
            d = (self.vessels & self.choroid).sum(1) / self.choroid.sum(1)
        d[~self.valid] = np.nan
        return d


def _rpe_band_rows() -> tuple[int, int]:
    """``RPE_BAND`` as a slice of the SLAB rows (``Volume.flat``'s last axis, ``bm_flat_bscan``'s first)."""
    z0 = -SLAB[0] // DEPTH_STEP  # BM row
    return z0 + RPE_BAND[0] // DEPTH_STEP, z0 + RPE_BAND[1] // DEPTH_STEP


def _below_bm(a: np.ndarray, top: np.ndarray, depth: int) -> np.ndarray:
    """``a`` (T, R, W[, C]) on the ``depth`` rows below ``top`` (T, W), 0 past the stored rows."""
    T, R, W = a.shape[:3]
    idx = np.rint(top).astype(np.intp)[:, None, :] + np.arange(depth)[None, :, None]  # (T, depth, W)
    inside = (idx >= 0) & (idx < R)
    idx = np.clip(idx, 0, R - 1)
    if a.ndim == 4:
        out = np.take_along_axis(a, np.broadcast_to(idx[..., None], (*idx.shape, a.shape[3])), axis=1)
    else:
        out = np.take_along_axis(a, idx, axis=1)
    out[~inside] = 0
    return out


def load_volume(out: Path, depth: int = VESSEL_DEPTH) -> Volume:
    """The :class:`Volume` written by :func:`extract_volume` in folder ``out``."""
    with np.load(out / "vesselness.npz") as z:
        row0, bm, dy = int(z["row0"]), z["bm"], z["dy"]
        valid = np.isfinite(dy)
        top = np.where(valid[:, None], np.nan_to_num(bm), 0) - row0  # BM as an index in the stored rows
        vessels = _below_bm(z["vessels"], top, depth) & valid[:, None, None]
        choroid = _below_bm(z["choroid"], top, depth) & valid[:, None, None]
    with np.load(out / "flat_amplitude.npz") as z:
        flat = z["flat"].astype(np.float32)
    T, _, W = vessels.shape
    spacing = (SCAN_MM / T, AXIAL_PIXEL_SIZE_MM, SCAN_MM / W)
    return Volume(out, flat, vessels, choroid, valid, spacing, top, depth)


# ------------------------------------------------------------------------------------------------
# 2. Planes
# ------------------------------------------------------------------------------------------------
@dataclass
class PlaneFit:
    """Nominal pattern -> volume: scale x by ``sx``, rotate by ``rot_deg``, flip the axes (``fx``, ``fy``), shift."""

    cx: float = 0.0
    cy: float = 0.0
    rot_deg: float = 0.0
    fx: int = 1
    fy: int = 1
    score: float = float("nan")  # mean NCC of the positions (a position without overlap counts 0)
    volume: str = ""
    scores: dict | None = None  # best coarse score of every candidate volume
    anchor: str = ""  # "disc": centre searched around the volume's disc centre; "": free search
    sx: float = 1.0  # scale of the pattern's x (along a parallel line), before the rotation
    signal: str = "slab"  # what was matched: "slab" (B-scan NCC) or "shadow" (retinal vessel shadows)
    # per position k (str key): (dx, dy) mm in the pattern frame, added to its line before the placement
    offsets: dict | None = None
    plane_scores: dict | None = None  # per position k (str key): NCC of its line after the offset

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> PlaneFit:
        return cls(**json.loads(path.read_text()))


def nominal_line(acq, k: int, n: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """``n`` A-scan centres (x, y) of position k in the pattern frame, and the line's unit direction."""
    s = ((np.arange(n) + 0.5) / n - 0.5) * SCAN_MM
    if acq.layout == "radial":
        a = np.deg2rad(acq.angle_deg[k])
        return s * np.cos(a), s * np.sin(a), (np.cos(a), np.sin(a))
    return s, np.full(n, float(acq.slow_mm[k])), (1.0, 0.0)


def _to_volume(x, y, fit: PlaneFit):
    c, s = np.cos(np.deg2rad(fit.rot_deg)), np.sin(np.deg2rad(fit.rot_deg))
    x = fit.sx * np.asarray(x)
    return fit.cx + fit.fx * (c * x - s * y), fit.cy + fit.fy * (s * x + c * y)


def plane_indices(acq, k: int, fit: PlaneFit, shape_tw: tuple[int, int], n: int):
    """Fractional (t, w) volume indices of the ``n`` A-scans of position k, and the plane normal
    as a unit vector along the volume axes (T, Z, W)."""
    x, y, (ux, uy) = nominal_line(acq, k, n)
    dx, dy = (fit.offsets or {}).get(str(k), (0.0, 0.0))
    X, Y = _to_volume(x + dx, y + dy, fit)
    dX, dY = _to_volume(ux, uy, PlaneFit(rot_deg=fit.rot_deg, fx=fit.fx, fy=fit.fy, sx=fit.sx))
    normal = np.array([float(dX), 0.0, -float(dY)])  # en face normal (-dY, dX) in (x, y), along (T, Z, W)
    t, w = _mm_to_index(X, Y, shape_tw)
    return t, w, normal / np.linalg.norm(normal)


def _mm_to_index(X, Y, shape_tw: tuple[int, int]):
    """Fractional (t, w) volume indices of volume-frame mm coordinates."""
    T, W = shape_tw
    return (Y / SCAN_MM + 0.5) * T - 0.5, (X / SCAN_MM + 0.5) * W - 0.5


def _bilinear(vol_tw: np.ndarray, t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(n, ...) bilinear samples of a (T, W, ...) array at fractional (t, w); NaN outside."""
    T, W = vol_tw.shape[:2]
    t0, w0 = np.floor(t).astype(np.intp), np.floor(w).astype(np.intp)
    inside = (t0 >= 0) & (t0 < T - 1) & (w0 >= 0) & (w0 < W - 1)
    t0, w0 = np.clip(t0, 0, T - 2), np.clip(w0, 0, W - 2)
    ft, fw = (t - t0)[:, None], (w - w0)[:, None]
    out = (
        (1 - ft) * (1 - fw) * vol_tw[t0, w0]
        + (1 - ft) * fw * vol_tw[t0, w0 + 1]
        + ft * (1 - fw) * vol_tw[t0 + 1, w0]
        + ft * fw * vol_tw[t0 + 1, w0 + 1]
    )
    out[~inside] = np.nan
    return out


def bm_flat_bscan(cycles: np.ndarray, masks: np.ndarray, n_cols: int) -> np.ndarray:
    """Mean B-scan of the cycle on SLAB around its BM, ``(Zs, n_cols)``. The BM is bridged over
    the optic disc (:func:`bridge_bm`); NaN only where there is no BM up to the B-scan edge."""
    img = cycles.mean(0, dtype=np.float32)
    bm, _ = clean_boundaries(*extract_boundaries_fast((masks.mean(0) > 0.5)[None]))
    bm = bridge_bm(bm[0], bm_outliers(bm[0]))
    H, W = img.shape
    rows = np.rint(np.nan_to_num(bm)[None, :] + np.arange(*SLAB, DEPTH_STEP)[:, None]).astype(np.intp)
    out = np.where((rows >= 0) & (rows < H), img[np.clip(rows, 0, H - 1), np.arange(W)], np.nan)
    out[:, ~np.isfinite(bm)] = np.nan
    f = W // n_cols
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column groups
        return np.nanmean(out[:, : f * n_cols].reshape(len(out), n_cols, f), axis=2)


def _ncc(a: np.ndarray, b: np.ndarray, min_frac: float = 0.25) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_frac * a.size:
        return 0.0  # too little overlap: no evidence either way
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def _score(acq, refs: dict, flat: np.ndarray, fit: PlaneFit) -> float:
    n = next(iter(refs.values())).shape[1]
    s = 0.0
    for k, ref in refs.items():
        t, w, _ = plane_indices(acq, k, fit, flat.shape[:2], n)
        s += _ncc(ref, _bilinear(flat, t, w).T)
    return s / acq.n_pos


@njit(cache=True)
def _ncc_planes(refs: np.ndarray, flat: np.ndarray, t: np.ndarray, w: np.ndarray, min_frac: float) -> float:
    """Sum over positions of ``_ncc(refs[p].T, _bilinear(flat, t[p], w[p]).T)``, in one pass.

    ``refs`` (P, n, Zs) and ``flat`` (T, W, Zs) C-contiguous; ``t``, ``w`` (P, n) fractional indices."""
    P, n, Z = refs.shape
    T, W = flat.shape[0], flat.shape[1]
    total = 0.0
    for p in range(P):
        cnt = 0
        sa = sb = saa = sbb = sab = 0.0
        for j in range(n):
            tj, wj = t[p, j], w[p, j]
            t0, w0 = int(np.floor(tj)), int(np.floor(wj))
            if t0 < 0 or t0 >= T - 1 or w0 < 0 or w0 >= W - 1:
                continue  # outside the volume: NaN, as in _bilinear
            ft, fw = tj - t0, wj - w0
            c00, c01, c10, c11 = (1 - ft) * (1 - fw), (1 - ft) * fw, ft * (1 - fw), ft * fw
            for z in range(Z):
                a = refs[p, j, z]
                if not np.isfinite(a):
                    continue
                b = (c00 * flat[t0, w0, z] + c01 * flat[t0, w0 + 1, z]
                     + c10 * flat[t0 + 1, w0, z] + c11 * flat[t0 + 1, w0 + 1, z])
                if not np.isfinite(b):
                    continue
                cnt += 1
                sa += a
                sb += b
                saa += a * a
                sbb += b * b
                sab += a * b
        if cnt == 0 or cnt < min_frac * n * Z:
            continue  # too little overlap: counts 0
        ma, mb = sa / cnt, sb / cnt
        va, vb = max(saa - cnt * ma * ma, 0.0), max(sbb - cnt * mb * mb, 0.0)
        total += (sab - cnt * ma * mb) / (np.sqrt(va * vb) + 1e-12)
    return total


class _Scorer:
    """``_score`` of the given references, with the pattern precomputed and the sampling and NCC
    compiled (:func:`_ncc_planes`)."""

    def __init__(self, acq, refs: dict, min_frac: float = 0.25):
        n = next(iter(refs.values())).shape[1]
        lines = [nominal_line(acq, k, n)[:2] for k in refs]
        self.x = np.array([x for x, _ in lines])  # (P, n) pattern frame, mm
        self.y = np.array([y for _, y in lines])
        self.refs = np.ascontiguousarray(np.stack([refs[k].T for k in refs]), dtype=np.float32)
        self.n_pos, self.min_frac = acq.n_pos, min_frac

    def __call__(self, flat: np.ndarray, fit: PlaneFit) -> float:
        T, W = flat.shape[:2]
        X, Y = _to_volume(self.x, self.y, fit)
        t = (Y / SCAN_MM + 0.5) * T - 0.5
        w = (X / SCAN_MM + 0.5) * W - 0.5
        return _ncc_planes(self.refs, flat, t, w, self.min_frac) / self.n_pos


def _nan_gaussian(a: np.ndarray, sigma_px) -> np.ndarray:
    """Gaussian smoothing that ignores NaN (normalised convolution); NaN stays NaN."""
    m = np.isfinite(a)
    num = gaussian_filter(np.where(m, a, 0.0).astype(np.float32), sigma_px)
    den = gaussian_filter(m.astype(np.float32), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~m] = np.nan
    return out


def _bandpass(a: np.ndarray, px_mm, smooth_mm: float) -> np.ndarray:
    px = np.asarray(px_mm, dtype=float)
    return _nan_gaussian(a, smooth_mm / px) - _nan_gaussian(a, SHADOW_HP_MM / px)


def shadow_profile(r, n: int, smooth_mm: float = SHADOW_SMOOTH_MM) -> np.ndarray:
    """(n,) retinal vessel shadows along position result ``r``: its mean B-scan's RPE band
    (``RPE_BAND``) averaged over depth, band-passed. The 1-D counterpart of :func:`shadow_map`."""
    a, b = _rpe_band_rows()
    img = bm_flat_bscan(r.cycles, r.cycle_masks, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without BM
        p = np.nanmean(img[a:b], axis=0)
    return _bandpass(p, SCAN_MM / n, smooth_mm)


def shadow_map(vol: Volume, smooth_mm: float = SHADOW_SMOOTH_MM) -> np.ndarray:
    """(T, W) retinal vessel shadows of the volume: :meth:`Volume.rpe_map`, band-passed."""
    return _bandpass(vol.rpe_map(), (vol.spacing_mm[0], vol.spacing_mm[2]), smooth_mm)


def refine_positions(
    acq,
    results,
    fit: PlaneFit,
    vol: Volume,
    n: int = 256,
    tol_mm: float = POSITION_TOL_MM,
    step_mm: float = POSITION_STEP_MM,
    verbose: bool = False,
) -> PlaneFit:
    """``fit`` with each position's own shift (``offsets``): the (dx, dy) in the pattern frame, within
    ``tol_mm`` of the shared placement, that best matches its shadow profile to :func:`shadow_map`
    (each position is a separate video, so the eye can sit a little differently in each).
    ``score`` becomes the mean of the positions' NCC (``plane_scores``)."""
    m = shadow_map(vol)[..., None]
    grid = np.arange(-tol_mm, tol_mm + 1e-9, step_mm)
    offsets, plane_scores = {}, {}
    for r in results:
        ref = shadow_profile(r, n)
        x, y, _ = nominal_line(acq, r.k, n)

        def ncc(dx, dy):
            t, w = _mm_to_index(*_to_volume(x + dx, y + dy, fit), m.shape[:2])
            return _ncc(ref, _bilinear(m, t, w)[:, 0])

        s0 = ncc(0.0, 0.0)
        best = max(((ncc(dx, dy), dx, dy) for dx in grid for dy in grid), key=lambda b: b[0])
        offsets[str(r.k)] = (float(best[1]), float(best[2]))
        plane_scores[str(r.k)] = float(best[0])
        if verbose:
            tqdm.write(f"    {acq.label(r.k)}: NCC {s0:.3f} -> {best[0]:.3f}, "
                       f"offset ({best[1]:+.3f}, {best[2]:+.3f}) mm")
    return replace(fit, offsets=offsets, plane_scores=plane_scores,
                   score=float(np.mean(list(plane_scores.values()))))


def find_planes(
    acq,
    results,
    volumes: list[Volume],
    signal: str = "shadow",
    shift_mm: float = 1.2,
    shift_step: float | None = None,
    rots_deg=None,
    scales=(0.9, 0.95, 1.0, 1.05, 1.1),
    flips=((1, 1), (1, -1), (-1, 1), (-1, -1)),
    anchor_disc: bool | None = None,
    verbose: bool = False,
) -> PlaneFit:
    """Best placement of the acquisition's B-scans among ``volumes``: grid search at coarse
    resolution over shift / x scale / rotation / flips, then a Nelder-Mead refinement of the shift
    and x scale (and of the rotation if ``rots_deg`` has more than one value) at full resolution.
    The x scale stays within the range of ``scales``.

    ``signal``: what is matched.

    - ``"shadow"``: the retinal vessel shadows. Each B-scan's RPE band projected along depth
      (:func:`shadow_profile`) against the volume's en face projection of the same band
      (:func:`shadow_map`), so each line is placed on the fundus. Vessels cross the lines at given
      positions, which pins both axes. Rotation searched (default -6..+6 deg), then each position
      gets its own small shift (:func:`refine_positions`).
    - ``"slab"``: NCC of the BM-flattened B-scans (retina + choroid) with the volume resampled along
      the planes. The layered retina looks alike over hundreds of microns, so this is poorly
      constrained, especially across parallel lines.

    ``anchor_disc`` (default: for radial acquisitions, which are centred on the optic disc): the
    pattern centre is searched within ``DISC_CENTRE_TOL_MM`` of each volume's disc centre
    (:meth:`Volume.disc_centre`) instead of within ``shift_mm`` of the volume centre.
    """
    shadow = signal == "shadow"
    if not shadow and signal != "slab":
        raise ValueError(f"signal must be 'shadow' or 'slab', not {signal!r}")
    if anchor_disc is None:
        anchor_disc = acq.layout == "radial"
    if shift_step is None:
        shift_step = 0.075 if shadow else 0.15
    if rots_deg is None:
        rots_deg = tuple(np.arange(-6.0, 6.1, 1.5)) if shadow else (0.0,)

    if shadow:
        coarse = _Scorer(acq, {r.k: shadow_profile(r, 256, SHADOW_COARSE_MM)[None] for r in results})
        fine = _Scorer(acq, {r.k: shadow_profile(r, 256)[None] for r in results})
    else:
        coarse = _Scorer(acq, {r.k: bm_flat_bscan(r.cycles, r.cycle_masks, 128)[::2] for r in results})
        fine = _Scorer(acq, {r.k: bm_flat_bscan(r.cycles, r.cycle_masks, 256) for r in results})

    def target(vol: Volume, is_coarse: bool) -> np.ndarray:
        """(T, W, Z) float32 the scorers sample."""
        if shadow:
            m = shadow_map(vol, SHADOW_COARSE_MM if is_coarse else SHADOW_SMOOTH_MM)[..., None]
        else:
            m = vol.flat[..., ::2] if is_coarse else vol.flat
        return np.ascontiguousarray(m, dtype=np.float32)

    best, scores, boxes = None, {}, {}
    for vol in volumes:
        if anchor_disc:
            c0 = vol.disc_centre()
            tol, step = DISC_CENTRE_TOL_MM, min(0.1, shift_step)
        else:
            c0, tol, step = (0.0, 0.0), shift_mm, shift_step
        offsets = np.arange(-tol, tol + 1e-9, step)
        flat = target(vol, True)
        top = None
        for fx, fy in flips:
            for rot in rots_deg:
                for sx in scales:
                    for dx in offsets:
                        for dy in offsets:
                            fit = PlaneFit(c0[0] + dx, c0[1] + dy, rot, fx, fy, volume=vol.name, sx=sx)
                            fit.score = coarse(flat, fit)
                            if top is None or fit.score > top.score:
                                top = fit
        boxes[vol.name] = (c0, tol)  # the centre's search box, kept by the refinement
        scores[vol.name] = top.score
        if verbose:
            where = f"disc at ({c0[0]:+.2f}, {c0[1]:+.2f}) mm, " if anchor_disc else ""
            tqdm.write(f"  {vol.name}: {where}coarse {top.score:.3f} at ({top.cx:+.2f}, {top.cy:+.2f}) mm, "
                  f"x scale {top.sx:.2f}, {top.rot_deg:+.1f} deg, flips ({top.fx:+d}, {top.fy:+d})")
        if best is None or top.score > best[0].score:
            best = (top, vol)

    fit, vol = best
    (c0x, c0y), tol = boxes[vol.name]
    flat = target(vol, False)
    s_lo, s_hi = min(scales), max(scales)
    free_rot = len(rots_deg) > 1

    def placement(p) -> PlaneFit:
        return PlaneFit(p[0], p[1], p[3] if free_rot else fit.rot_deg, fit.fx, fit.fy, sx=p[2])

    def loss(p):
        # The centre stays within the search box and the scale within its range: outside, the
        # score drops away
        excess = max(abs(p[0] - c0x) - tol, abs(p[1] - c0y) - tol, 0.0) + max(s_lo - p[2], p[2] - s_hi, 0.0)
        return -fine(flat, placement(p)) + 10 * excess

    x0 = [fit.cx, fit.cy, fit.sx] + ([fit.rot_deg] if free_rot else [])
    rot_step = float(np.diff(rots_deg).min()) / 2 if free_rot else 0.0
    steps = [shift_step / 2, shift_step / 2, 0.02] + ([rot_step] if free_rot else [])
    simplex = np.vstack([x0] + [np.add(x0, np.eye(len(x0))[i] * d) for i, d in enumerate(steps)])
    res = minimize(loss, x0, method="Nelder-Mead",
                   options=dict(xatol=0.005, fatol=1e-4, initial_simplex=simplex, maxiter=400))
    p = placement(res.x)
    score = fine(flat, p)  # without the penalty
    out = PlaneFit(float(p.cx), float(p.cy), float(p.rot_deg), fit.fx, fit.fy, float(score), vol.name, scores,
                   anchor="disc" if anchor_disc else "", sx=float(p.sx), signal=signal)
    if verbose:
        tqdm.write(f"  -> {vol.name}: NCC {out.score:.3f} at ({out.cx:+.2f}, {out.cy:+.2f}) mm, "
                   f"x scale {out.sx:.3f}, {out.rot_deg:+.1f} deg")
    if shadow:
        out = refine_positions(acq, results, out, vol, verbose=verbose)
    return out


def match_panels(acq, results, fit: PlaneFit, vol: Volume, n_cols: int = 256):
    """``{k: (multiloc mean B-scan, the volume along the plane)}`` on the matching slab, to check a fit."""
    out = {}
    for r in results:
        t, w, _ = plane_indices(acq, r.k, fit, vol.flat.shape[:2], n_cols)
        out[r.k] = (bm_flat_bscan(r.cycles, r.cycle_masks, n_cols), _bilinear(vol.flat, t, w).T)
    return out


# ------------------------------------------------------------------------------------------------
# 3. Features along the planes
# ------------------------------------------------------------------------------------------------
def _project_on_common(x: np.ndarray, min_bins: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of each column of ``x`` (T, n) on the median waveform over columns.

    Per column, over its tracked bins: ``x - mean ≈ a * (g - mean)``. Returns the peak-to-peak of
    ``a * g`` (signed) and the R² of the fit, NaN where fewer than ``min_bins`` bins are tracked.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xc = x - np.nanmean(x, 0)
        g = np.nanmedian(xc, 1)  # (T,)
    m = np.isfinite(xc) & np.isfinite(g)[:, None]
    n_ok = m.sum(0)
    g_full = np.broadcast_to(g[:, None], x.shape)
    xm, gm = np.where(m, xc, 0.0), np.where(m, g_full, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(m, xm - xm.sum(0) / n_ok, 0.0)
        gm = np.where(m, gm - gm.sum(0) / n_ok, 0.0)
        a = (xm * gm).sum(0) / (gm**2).sum(0)
        ss_tot = (xm**2).sum(0)
        r2 = 1 - ((xm - a * gm) ** 2).sum(0) / ss_tot
    amp = a * (np.nanmax(g) - np.nanmin(g))
    bad = n_ok < min_bins
    amp[bad] = r2[bad] = np.nan
    return amp, r2


def column_pulsation(r, edge_px: int = EDGE_PX) -> dict[str, np.ndarray]:
    """Per-column pulsation of position result ``r`` (px, over one cycle), NaN where untracked.

    ``rpe_ptp`` / ``csi_ptp``: peak-to-peak axial displacement of each boundary; ``dthick_ptp``:
    of the local thickness (CSI - RPE); ``thick_px``: the thickness at the reference bin;
    ``strain``: ``dthick_ptp / thick_px``.

    ``*_amp`` / ``*_r2``: each column's trace projected on the position's common waveform (the
    median over columns), so every column is read at the same timing: ``*_amp`` is the peak-to-peak
    of the fitted component (px, negative in antiphase), ``*_r2`` the fraction of the column's
    variance it explains.
    """
    W = r.cycles.shape[2]
    ref, disp = np.asarray(r.ref_coords), np.asarray(r.displacement)  # (N, 2), (T, N, 2)
    half = len(ref) // 2  # RPE left to right, then CSI right to left (reference_boundary_points)
    cols = ref[:half, 0].astype(np.intp)
    if not np.array_equal(ref[half:, 0][::-1].astype(np.intp), cols):
        raise ValueError("boundary points are not one RPE + one CSI point per column")
    rpe = ref[None, :half, 1] + disp[:, :half, 1]
    csi = (ref[None, half:, 1] + disp[:, half:, 1])[:, ::-1]
    thick = csi - rpe

    def ptp(a):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(a, 0) - np.nanmin(a, 0)

    out = {"thick_px": np.full(W, np.nan)}
    out["thick_px"][cols] = thick[0]
    for name, x in (("rpe", rpe), ("csi", csi), ("dthick", thick)):
        amp, r2 = _project_on_common(x)
        for suffix, v in (("ptp", ptp(x)), ("amp", amp), ("r2", r2)):
            out[f"{name}_{suffix}"] = np.full(W, np.nan)
            out[f"{name}_{suffix}"][cols] = v
    for a in out.values():
        a[:edge_px] = a[W - edge_px:] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        out["strain"] = out["dthick_ptp"] / out["thick_px"]
    return out


def column_features(acq, k: int, fit: PlaneFit, vol: Volume, n: int) -> dict[str, np.ndarray]:
    """Vessel features of the volume under each of the ``n`` A-scans of position k (nearest voxel column).

    ``thick_mm``: choroid thickness; ``density``: vessel fraction of the choroid, also over its inner
    and outer halves (``density_inner`` toward the BM, ``density_outer`` toward the sclera);
    ``calibre_mean`` / ``calibre_max`` (mm) over the vessel voxels; ``crossing``: mean |cos| between
    the vessel axis and the plane normal (1: vessels cross the B-scan, seen as round lumens; 0: they
    run inside it), and ``crossing_w``, the same weighted by calibre squared (the large vessels).
    """
    t, w, normal = plane_indices(acq, k, fit, vol.choroid.shape[::2], n)
    T, Z, W = vol.choroid.shape
    ti, wi = np.rint(t).astype(np.intp), np.rint(w).astype(np.intp)
    ok = (ti >= 0) & (ti < T) & (wi >= 0) & (wi < W)
    ti, wi = np.clip(ti, 0, T - 1), np.clip(wi, 0, W - 1)
    ok &= vol.valid[ti]

    ch = vol.choroid[ti, :, wi]  # (n, Z)
    v = vol.vessels[ti, :, wi] & ch
    cal = vol.calibre[ti, :, wi].astype(np.float32)
    cos = np.abs(vol.direction[ti, :, wi].astype(np.float32) @ normal)  # (n, Z)
    n_ch, n_v = ch.sum(1), v.sum(1)
    half = (np.arange(Z)[None, :] < n_ch[:, None] / 2)  # the choroid starts at the BM (row 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        f = dict(
            thick_mm=n_ch * vol.spacing_mm[1],
            density=n_v / n_ch,
            density_inner=(v & half).sum(1) / (ch & half).sum(1),
            density_outer=(v & ~half).sum(1) / (ch & ~half).sum(1),
            calibre_mean=(cal * v).sum(1) / n_v,
            calibre_max=np.where(n_v > 0, (cal * v).max(1), np.nan),
            crossing=(cos * v).sum(1) / n_v,
            crossing_w=(cos * cal**2 * v).sum(1) / (cal**2 * v).sum(1),
        )
    for a in f.values():
        a[~ok | (n_ch == 0)] = np.nan
    f["x_mm"] = ((np.arange(n) + 0.5) / n - 0.5) * SCAN_MM
    return f


def plane_table(acq, results, fit: PlaneFit, vol: Volume) -> pd.DataFrame:
    """One row per A-scan of every position: pulsation (``column_pulsation``), vessel features
    (``column_features``) and the position's global measures (``dA_ptp``, ``dA_rel``, ``bpm``)."""
    rows = []
    for r in results:
        n = r.cycles.shape[2]
        d = dict(column_features(acq, r.k, fit, vol, n), **column_pulsation(r))
        d["col"] = np.arange(n)
        df = pd.DataFrame(d)
        dA = np.asarray(r.deltaA, dtype=float)
        df["k"], df["label"] = r.k, acq.label(r.k)
        df["dA_ptp"] = np.nanmax(dA) - np.nanmin(dA)
        df["dA_rel"] = df["dA_ptp"] / r.minA
        df["bpm"] = r.fold.cardiac_bpm
        rows.append(df)
    return pd.concat(rows, ignore_index=True)
