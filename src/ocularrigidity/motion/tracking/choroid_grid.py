"""Choroid-coordinate grid tracking of folded cardiac cycles: displacement and strain.

In each tracked column, ``n_depth`` points run from the RPE (level 0) to the CSI
(level 1) of the choroid mask shared by the bin-0 masks of every cycle, and
``n_extra`` more at the same spacing continue above the RPE (levels < 0) and
below the CSI (levels > 1). Each cycle is tracked against its own bin 0 with
pyramidal Lucas-Kanade plus a forward-backward check. Displacements are
``(x, y)`` in px, positive ``y`` downward.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class ChoroidGridConfig:
    col_step: int = 8
    col_margin: int = 0
    min_thickness_px: int = 1
    n_depth: int = 25
    n_extra: int = 5
    lk_window_x: int = 35
    lk_window_y: int = 35
    lk_levels: int = 3
    fb_threshold: float = 0.5
    min_valid_fraction: float = 0.5
    n_harmonics: int = 3
    strain_window: int = 5
    summary_min_thickness_px: int | None = None  # columns kept in summaries; None = lk_window_y

    @property
    def summary_thickness_px(self) -> int:
        """Thinner columns put the RPE and CSI points in one LK window and measure no thickness change."""
        return self.lk_window_y if self.summary_min_thickness_px is None else self.summary_min_thickness_px

    @property
    def lk_params(self) -> dict:
        return dict(
            winSize=(self.lk_window_x, self.lk_window_y),
            maxLevel=self.lk_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            minEigThreshold=1e-4,
        )


@dataclass
class ChoroidGrid:
    cols: np.ndarray  # (n_cols,) image columns
    levels: np.ndarray  # (n_levels,) normalized depth, 0 = RPE, 1 = CSI, beyond = outside the choroid
    rpe: np.ndarray  # (W,) first choroid row of the common mask
    csi: np.ndarray  # (W,) last choroid row of the common mask
    common: np.ndarray  # (H, W) choroid in every cycle's bin 0
    xy: np.ndarray  # (n_cols, n_levels, 2) reference positions, (x, y)
    i_rpe: int  # level index of the RPE
    i_csi: int  # level index of the CSI

    @property
    def points(self) -> np.ndarray:
        return self.xy.reshape(-1, 2)

    @property
    def shape(self) -> tuple[int, int]:
        return self.xy.shape[:2]

    @property
    def thickness(self) -> np.ndarray:
        """Choroid thickness of each tracked column at bin 0, px."""
        return self.csi[self.cols] - self.rpe[self.cols]

    @property
    def inside(self) -> np.ndarray:
        """Levels between the RPE and the CSI, both included."""
        return (self.levels >= 0) & (self.levels <= 1)


@dataclass
class ChoroidMotion:
    grid: ChoroidGrid
    raw: np.ndarray  # (n_cycles, n_bins, n_cols, n_depth, 2) px, NaN where rejected
    filled: np.ndarray  # same, NaN filled periodically along the cycle
    fitted: np.ndarray  # same, harmonic fit, 0 at bin 0
    strain_fit: dict  # axial / lateral / area, (n_cycles, n_bins, n_cols, n_depth)
    strain_raw: dict  # same, from ``filled``


def build_grid(masks: np.ndarray, n_cycles: int, n_bins: int, config: ChoroidGridConfig) -> ChoroidGrid:
    H, W = masks.shape[1:]
    common = masks[np.arange(n_cycles) * n_bins].all(axis=0)
    has_choroid = common.any(axis=0)
    rpe = np.argmax(common, axis=0)
    csi = H - 1 - np.argmax(common[::-1], axis=0)

    cols = np.arange(config.col_margin, W - config.col_margin, config.col_step)
    cols = cols[has_choroid[cols] & (csi[cols] - rpe[cols] >= config.min_thickness_px)]
    if cols.size < config.strain_window:
        raise ValueError(f"{cols.size} columns have choroid in every cycle's bin 0")

    levels = np.arange(-config.n_extra, config.n_depth + config.n_extra) / (config.n_depth - 1)
    x = np.broadcast_to(cols[:, None], (cols.size, levels.size))
    y = np.clip(rpe[cols, None] + levels[None, :] * (csi[cols] - rpe[cols])[:, None], 0, H - 1)
    xy = np.stack([x, y], axis=-1).astype(np.float32)
    i_rpe = config.n_extra
    return ChoroidGrid(
        cols=cols, levels=levels, rpe=rpe, csi=csi, common=common, xy=xy,
        i_rpe=i_rpe, i_csi=i_rpe + config.n_depth - 1,
    )


def track_cycle(frames: np.ndarray, points: np.ndarray, config: ChoroidGridConfig) -> np.ndarray:
    """Displacement ``(len(frames), N, 2)`` of ``points`` from frame 0, NaN where rejected."""
    params = config.lk_params
    reference = frames[0]
    p0 = points.reshape(-1, 1, 2).astype(np.float32)
    displacement = np.full((len(frames), len(points), 2), np.nan, dtype=np.float32)
    displacement[0] = 0.0
    guess = p0.copy()
    for t in range(1, len(frames)):
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            reference, frames[t], p0, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params
        )
        back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            frames[t], reference, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params
        )
        fb_error = np.linalg.norm(back[:, 0] - p0[:, 0], axis=1)
        ok = status[:, 0].astype(bool) & status_back[:, 0].astype(bool) & (fb_error < config.fb_threshold)
        displacement[t, ok] = p1[ok, 0] - p0[ok, 0]
        guess[ok] = p1[ok]
    return displacement


def fill_periodic(series: np.ndarray, min_valid_fraction: float) -> np.ndarray:
    """Periodic linear interpolation over NaN along axis 0 of ``(n_bins, N, 2)``."""
    out = series.copy()
    n = len(out)
    t = np.arange(n)
    for i in np.flatnonzero(np.isnan(out).any(axis=(0, 2))):
        for c in range(out.shape[2]):
            valid = np.isfinite(out[:, i, c])
            if valid.sum() < min_valid_fraction * n:
                out[:, i, c] = np.nan
            else:
                out[:, i, c] = np.interp(t, t[valid], out[valid, i, c], period=n)
    return out


def harmonic_fit(series: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Keep the mean and the first ``n_harmonics`` harmonics along axis 0 (periodic)."""
    spectrum = np.fft.rfft(series, axis=0)
    spectrum[n_harmonics + 1 :] = 0
    return np.fft.irfft(spectrum, n=series.shape[0], axis=0)


def lsq_slope(u: np.ndarray, coord: np.ndarray, window: int, axis: int, max_gap: float | None = None) -> np.ndarray:
    """Least-squares slope du/dcoord over a centered window of ``window`` points along ``axis``.

    Same shape as ``u``. NaN where the window does not fit, contains NaN, or
    spans two consecutive points more than ``max_gap`` apart in ``coord``.
    """
    coord = np.broadcast_to(coord, u.shape)
    u = np.moveaxis(u, axis, -1)
    coord = np.moveaxis(coord, axis, -1)
    u_w = sliding_window_view(u, window, axis=-1)
    c_w = sliding_window_view(coord, window, axis=-1)
    c_centered = c_w - c_w.mean(axis=-1, keepdims=True)
    slope = (c_centered * (u_w - u_w.mean(axis=-1, keepdims=True))).sum(axis=-1) / (c_centered**2).sum(axis=-1)
    if max_gap is not None:
        slope = np.where(np.abs(np.diff(c_w, axis=-1)).max(axis=-1) > max_gap, np.nan, slope)
    out = np.full(u.shape, np.nan, dtype=np.float32)
    half = window // 2
    out[..., half : half + slope.shape[-1]] = slope
    return np.moveaxis(out, -1, axis)


def strain_components(disp: np.ndarray, xy: np.ndarray, window: int, max_col_gap: float) -> dict:
    """Lagrangian strain of a ``(..., n_cols, n_depth, 2)`` displacement in px.

    axial = du_y/dY, lateral = du_x/dX, area = det(I + grad u) - 1. Negative is compression.
    """
    X, Y = xy[..., 0], xy[..., 1]
    duy_dy = lsq_slope(disp[..., 1], Y, window, axis=-1)
    dux_dy = lsq_slope(disp[..., 0], Y, window, axis=-1)
    dux_dx = lsq_slope(disp[..., 0], X, window, axis=-2, max_gap=max_col_gap)
    duy_dx = lsq_slope(disp[..., 1], X, window, axis=-2, max_gap=max_col_gap)
    area = (1 + dux_dx) * (1 + duy_dy) - dux_dy * duy_dx - 1
    return {"axial": duy_dy, "lateral": dux_dx, "area": area}


def reproducibility_snr(per_cycle: np.ndarray) -> np.ndarray:
    """Std over bins of the cycle mean, over the standard error of that mean.

    ``per_cycle`` is ``(n_cycles, n_bins, ...)``; the result is ``(...)``.
    """
    n = per_cycle.shape[0]
    mean = per_cycle.mean(axis=0)
    within = ((per_cycle - mean) ** 2).sum(axis=0).mean(axis=0) / (n - 1)
    return mean.std(axis=0) / np.sqrt(within / n + 1e-12)


def conditioning(reference_frames: np.ndarray, xy: np.ndarray, window: tuple[int, int]) -> dict:
    """LK conditioning at the grid points over a ``(width, height)`` window, averaged over the reference frames.

    min_eig: smallest eigenvalue of the mean structure tensor (2D). axial_energy: mean
    squared vertical gradient (what axial-only tracking needs).
    """
    min_eigs, axial_energies = [], []
    for f in reference_frames.astype(np.float32):
        gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)
        a, b, c = (cv2.boxFilter(g, -1, window) for g in (gx * gx, gx * gy, gy * gy))
        min_eigs.append((a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b**2))
        axial_energies.append(c)
    min_eig, axial_energy = np.mean(min_eigs, axis=0), np.mean(axial_energies, axis=0)
    gy = np.clip(np.round(xy[..., 1]).astype(int), 0, min_eig.shape[0] - 1)
    gx = np.clip(np.round(xy[..., 0]).astype(int), 0, min_eig.shape[1] - 1)
    return {"min_eig": min_eig[gy, gx], "axial_energy": axial_energy[gy, gx]}


def track_choroid(
    video: np.ndarray, masks: np.ndarray, n_cycles: int, n_bins: int, config: ChoroidGridConfig
) -> ChoroidMotion:
    """Grid, tracking, gap filling, harmonic fit and strain of one folded video."""
    grid = build_grid(masks, n_cycles, n_bins, config)
    n_cols, n_depth = grid.shape
    shape = (n_cycles, n_bins, n_cols, n_depth, 2)

    raw = np.stack([track_cycle(video[c * n_bins : (c + 1) * n_bins], grid.points, config) for c in range(n_cycles)])
    filled = np.stack([fill_periodic(raw[c], config.min_valid_fraction) for c in range(n_cycles)])
    fitted = np.stack([harmonic_fit(filled[c], config.n_harmonics) for c in range(n_cycles)])
    fitted -= fitted[:, :1]

    raw, filled, fitted = (a.reshape(shape).astype(np.float32) for a in (raw, filled, fitted))
    max_col_gap = 1.5 * config.col_step
    return ChoroidMotion(
        grid=grid,
        raw=raw,
        filled=filled,
        fitted=fitted,
        strain_fit=strain_components(fitted, grid.xy, config.strain_window, max_col_gap),
        strain_raw=strain_components(filled, grid.xy, config.strain_window, max_col_gap),
    )
