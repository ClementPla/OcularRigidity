"""Choroidal displacement and strain of every folded cycle of a cohort run.

For each PLEX video with ``one_cycle/<video>/one_cycle.mkv`` and
``measures/<video>/{measure.pkl,segmented_cycles.npz}`` under ``--root``, writes
``<root>/<output-name>/<video>/``:

    analysis.npz   grid, tracked and fitted displacement, strain, reproducibility,
                   LK conditioning, ΔCT series (segmentation, tracking, pipeline)
    summary.json   scalar summary, one row of ``<output-name>/summary.csv``
    figures/*.png  ΔCT check, displacement and strain kymographs, maps, profiles
    videos/*.mp4   tracking overlay, dense displacement, dense strain

Method: ``ocularrigidity.motion.tracking.choroid_grid``. Strain is relative to
bin 0 (thickness minimum); negative is compression.

    python -m ocularrigidity.scripts.pulsation.choroid_motion \\
        --root /media/clement/HD/Santiago/OcularRigidity/FullPipeline-SINC-PlexAll --workers 12
"""

import argparse
import json
import os
import sqlite3
import subprocess
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
from tqdm.auto import tqdm

from ocularrigidity.consts import (
    AXIAL_PIXEL_SIZE_MM,
    MEASUREMENTS_PATH,
    ROOT_CARDIAC_PIPELINE,
    TRANVERSAL_PIXEL_SIZE_MM,
)
from ocularrigidity.data.compression import read_gray
from ocularrigidity.data.io import load_mask
from ocularrigidity.motion.tracking.choroid_grid import (
    ChoroidGridConfig,
    ChoroidMotion,
    conditioning,
    reproducibility_snr,
    track_choroid,
)
from ocularrigidity.scripts._logging import setup_logging

PLEX_KINDS = {"plex_macular": "Plex Macular Video", "plex_onh": "Plex ONH Video"}
STRAIN_KEYS = ("axial", "lateral", "area")
DEPTH_BANDS = {
    "above": (-np.inf, 0.0),
    "inner": (0.0, 1 / 3),
    "middle": (1 / 3, 2 / 3),
    "outer": (2 / 3, 1.0),
    "below": (1.0, np.inf),
}
CROP_MARGIN = 80
ARROW_GAIN = 2.
VIDEO_FPS = 15

RDBU = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
        "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"]  # fmt: skip
MAGMA = ["#000004", "#231151", "#5f187f", "#982d80", "#d3436e", "#f8765c", "#febb81", "#fcfdbf"]


# --- Videos ----------------------------------------------------------------


def list_videos(root: Path, kinds: list[str]) -> pd.DataFrame:
    """PLEX videos of these kinds whose folded cycle, measure and cycle masks exist."""
    names = {PLEX_KINDS[k].lower(): k for k in kinds}
    with sqlite3.connect(f"file:{MEASUREMENTS_PATH}?mode=ro", uri=True) as con:
        df = pd.read_sql_query("SELECT MeasureName, MeasureValue FROM measurements", con)
    df = df[df["MeasureName"].str.lower().isin(names)].dropna(subset=["MeasureValue"])
    df = df[~df["MeasureValue"].str.startswith("\\\\Usereve")].copy()
    df["video"] = df["MeasureValue"].str.replace("\\", "/", regex=False).str.strip().str.strip("/")
    df["kind"] = df["MeasureName"].str.lower().map(names)
    df = df.drop_duplicates("video")[["video", "kind"]]
    present = [
        (root / "one_cycle" / v / "one_cycle.mkv").exists()
        and (root / "measures" / v / "measure.pkl").exists()
        and (root / "measures" / v / "segmented_cycles.npz").exists()
        for v in df["video"]
    ]
    return df[present].reset_index(drop=True)


# --- Derived quantities ----------------------------------------------------


def pipeline_delta_ct(root: Path, video: str, masks: np.ndarray, n_cycles: int, n_bins: int) -> np.ndarray:
    """The pipeline's ΔCT series (µm, from bin 0) per cycle, from ``deltaA_per_cycle.pkl``."""
    from ocularrigidity.thickness.delta import measure_delta_ct_from_disp

    out = np.full((n_cycles, n_bins), np.nan)
    path = root / "measures" / video / "deltaA_per_cycle.pkl"
    if not path.exists():
        return out
    saved = pd.read_pickle(path)
    for c in range(n_cycles):
        try:
            result = measure_delta_ct_from_disp(
                saved["displacement_per_cycle"][c],
                saved["reference_coordinates_per_cycle"][c],
                masks[c * n_bins : c * n_bins + 1],
                reference_frame_idx=0,
                axial_mm_per_px=AXIAL_PIXEL_SIZE_MM,
                transversal_mm_per_px=TRANVERSAL_PIXEL_SIZE_MM,
            )
        except Exception:  # noqa: BLE001
            continue
        series = result.ct_series_mm * 1e3
        out[c] = series - series[0]
    return out


def derive(motion: ChoroidMotion, video_frames: np.ndarray, masks: np.ndarray, n_cycles: int, n_bins: int,
           config: ChoroidGridConfig) -> dict:
    """Everything the figures, videos and summary use, in µm / % where it applies."""
    grid = motion.grid
    n_cols = grid.shape[0]
    i_rpe, i_csi, inside = grid.i_rpe, grid.i_csi, grid.inside
    use = grid.thickness >= config.summary_thickness_px  # columns entering the summaries
    axial_um = AXIAL_PIXEL_SIZE_MM * 1e3
    um_per_px = np.array([TRANVERSAL_PIXEL_SIZE_MM * 1e3, axial_um], dtype=np.float32)
    Y = grid.xy[..., 1]

    fitted_um = motion.fitted * um_per_px
    filled_um = motion.filled * um_per_px
    fitted_rel_um = fitted_um - fitted_um[:, :, :, i_rpe : i_rpe + 1]
    median_um = np.nanmedian(fitted_um, axis=0)
    median_rel_um = np.nanmedian(fitted_rel_um, axis=0)

    thickness_um = masks[:, :, grid.cols].sum(axis=1).reshape(n_cycles, n_bins, n_cols) * axial_um
    dct_seg = np.nanmedian((thickness_um - thickness_um[:, :1])[..., use], axis=2)
    dct_track = np.nanmedian((fitted_um[..., i_csi, 1] - fitted_um[..., i_rpe, 1])[..., use], axis=2)
    dct_track_raw = np.nanmedian((filled_um[..., i_csi, 1] - filled_um[..., i_rpe, 1])[..., use], axis=2)
    ct_ref_um = np.nanmedian(thickness_um[:, 0][..., use], axis=1)

    raw_rel = filled_um[..., 1] - filled_um[..., i_rpe : i_rpe + 1, 1]
    disp_snr = reproducibility_snr(raw_rel)
    disp_snr[:, i_rpe] = np.nan
    amplitude_um = np.ptp(median_rel_um[..., 1], axis=0)
    peak_bin_map = np.argmax(np.abs(np.nan_to_num(median_rel_um[..., 1])), axis=0).astype(float)
    peak_bin_map[np.isnan(amplitude_um)] = np.nan

    median_strain = {k: np.nanmedian(v, axis=0) for k, v in motion.strain_fit.items()}
    strain_snr = reproducibility_snr(motion.strain_raw["axial"])
    dct_median = np.nanmedian(dct_track, axis=0)
    peak_bin = int(np.nanargmax(dct_median)) if np.isfinite(dct_median).any() else 0

    whole_track = np.nanmedian(
        ((motion.fitted[..., i_csi, 1] - motion.fitted[..., i_rpe, 1]) / (Y[:, i_csi] - Y[:, i_rpe]))[..., use],
        axis=-1,
    )
    whole_seg = dct_seg / ct_ref_um[:, None]
    mean_axial = np.nanmedian(np.nanmean(motion.strain_fit["axial"][..., inside], axis=-1)[..., use], axis=-1)

    reference_frames = video_frames[np.arange(n_cycles) * n_bins]
    cond = conditioning(reference_frames, grid.xy, (config.lk_window_x, config.lk_window_y))
    rejection = np.isnan(motion.raw[..., 0]).mean(axis=(0, 1))

    return dict(
        fitted_um=fitted_um, filled_um=filled_um, fitted_rel_um=fitted_rel_um,
        median_um=median_um, median_rel_um=median_rel_um,
        thickness_um=thickness_um, ct_ref_um=ct_ref_um,
        dct_seg=dct_seg, dct_track=dct_track, dct_track_raw=dct_track_raw,
        disp_snr=disp_snr, amplitude_um=amplitude_um, peak_bin_map=peak_bin_map,
        median_strain=median_strain, strain_snr=strain_snr, peak_bin=peak_bin,
        whole_track=whole_track, whole_seg=whole_seg, mean_axial=mean_axial,
        min_eig=cond["min_eig"], axial_energy=cond["axial_energy"], rejection=rejection,
        summary_columns=use,
    )  # fmt: skip


def _band_mask(levels: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """``lo <= level < hi``, except that the CSI (level 1) belongs to the outer third, not below."""
    lo, hi = bounds
    above_lo = levels > lo if lo == 1.0 else levels >= lo
    below_hi = levels <= hi if hi == 1.0 else levels < hi
    return above_lo & below_hi


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def summarize(video: str, kind: str, measure, motion: ChoroidMotion, d: dict, pipeline_dct: np.ndarray,
              elapsed: float) -> dict:
    grid = motion.grid
    levels, inside = grid.levels, grid.inside
    p = d["peak_bin"]
    use = d["summary_columns"]
    disp_snr, strain_snr = d["disp_snr"][use][:, inside], d["strain_snr"][use][:, inside]
    row = dict(
        video=video,
        kind=kind,
        bpm=float(measure.cardiac_freq) * 60,
        n_cycles=int(measure.n_cycle),
        n_bins=int(measure.n_bins),
        n_cols=int(grid.shape[0]),
        n_cols_summary=int(use.sum()),
        n_depth=int(inside.sum()),
        n_extra=int(grid.i_rpe),
        ct_ref_um=np.nanmedian(d["ct_ref_um"]),
        rejected=np.nanmean(d["rejection"][use][:, inside]),
        dct_seg_p2p_um=np.nanmedian(np.ptp(d["dct_seg"], axis=1)),
        dct_track_p2p_um=np.nanmedian(np.ptp(d["dct_track"], axis=1)),
        dct_track_raw_p2p_um=np.nanmedian(np.ptp(d["dct_track_raw"], axis=1)),
        dct_pipeline_p2p_um=np.nanmedian(np.ptp(pipeline_dct, axis=1)),
        disp_snr_median=np.nanmedian(disp_snr),
        disp_snr_frac_ge2=np.nanmean(disp_snr[np.isfinite(disp_snr)] >= 2),
        strain_snr_median=np.nanmedian(strain_snr),
        strain_snr_frac_ge2=np.nanmean(strain_snr[np.isfinite(strain_snr)] >= 2),
        peak_bin=p,
        whole_strain_track_pct=100 * np.nanmedian(d["whole_track"][:, p]),
        whole_strain_seg_pct=100 * np.nanmedian(d["whole_seg"][:, p]),
        mean_local_axial_strain_pct=100 * np.nanmedian(d["mean_axial"][:, p]),
        elapsed_s=elapsed,
    )
    for name, bounds in DEPTH_BANDS.items():
        sel = _band_mask(levels, bounds)
        if not sel.any():
            continue
        row[f"rejected_{name}"] = np.nanmean(d["rejection"][use][:, sel])
        row[f"min_eig_{name}"] = np.nanmedian(d["min_eig"][use][:, sel])
        row[f"axial_energy_{name}"] = np.nanmedian(d["axial_energy"][use][:, sel])
        row[f"strain_snr_{name}"] = np.nanmedian(d["strain_snr"][use][:, sel])
        for key in STRAIN_KEYS:
            row[f"{key}_strain_{name}_pct"] = 100 * np.nanmedian(d["median_strain"][key][p][use][:, sel])
    for c in range(row["n_cycles"]):
        row[f"dct_seg_p2p_um_c{c + 1}"] = np.ptp(d["dct_seg"][c])
        row[f"dct_track_p2p_um_c{c + 1}"] = np.ptp(d["dct_track"][c])
        row[f"dct_pipeline_p2p_um_c{c + 1}"] = np.ptp(pipeline_dct[c])
    return {k: (_finite(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


def save_arrays(path: Path, motion: ChoroidMotion, d: dict, pipeline_dct: np.ndarray) -> None:
    grid = motion.grid
    np.savez_compressed(
        path,
        cols=grid.cols, levels=grid.levels, grid_xy=grid.xy, i_rpe=grid.i_rpe, i_csi=grid.i_csi,
        rpe=grid.rpe[grid.cols], csi=grid.csi[grid.cols],
        raw_px=motion.raw, fitted_px=motion.fitted,
        **{f"strain_{k}": v for k, v in motion.strain_fit.items()},
        **{f"median_strain_{k}": v for k, v in d["median_strain"].items()},
        disp_snr=d["disp_snr"], strain_snr=d["strain_snr"],
        amplitude_um=d["amplitude_um"], peak_bin_map=d["peak_bin_map"],
        thickness_um=d["thickness_um"], dct_seg=d["dct_seg"], dct_track=d["dct_track"],
        dct_track_raw=d["dct_track_raw"], dct_pipeline=pipeline_dct,
        whole_track=d["whole_track"], whole_seg=d["whole_seg"], mean_axial=d["mean_axial"],
        min_eig=d["min_eig"], axial_energy=d["axial_energy"], rejection=d["rejection"],
        peak_bin=d["peak_bin"], summary_columns=d["summary_columns"],
    )  # fmt: skip


# --- Figures ---------------------------------------------------------------


def _crop(grid) -> tuple[int, int]:
    top = max(int(grid.xy[..., 1].min()) - CROP_MARGIN, 0)
    bottom = min(int(np.ceil(grid.xy[..., 1].max())) + CROP_MARGIN, grid.common.shape[0])
    return top, bottom


def _boundaries(ax, horizontal=True):
    line = ax.axhline if horizontal else ax.axvline
    for level in (0.0, 1.0):
        line(level, color="k", lw=0.8, ls=":")


def _kymographs(rows, levels, n_cycles, n_bins, unit, path, scale=1.0, percentile=None):
    fig, axes = plt.subplots(len(rows), n_cycles + 1, figsize=(4 * (n_cycles + 1), 3.5 * len(rows)),
                             sharex=True, sharey=True, squeeze=False)  # fmt: skip
    for row_axes, (label, per_cycle, median) in zip(axes, rows):
        panels = [(f"cycle {c + 1}", np.nanmedian(per_cycle[c], axis=1)) for c in range(n_cycles)]
        panels.append(("median of cycles", np.nanmedian(median, axis=1)))
        stacked = np.abs(np.stack([p for _, p in panels])) * scale
        limit = np.nanpercentile(stacked, percentile) if percentile else np.nanmax(stacked)
        limit = limit if np.isfinite(limit) and limit > 0 else 1.0
        for ax, (title, kymo) in zip(row_axes, panels):
            half = (levels[1] - levels[0]) / 2
            im = ax.imshow(scale * kymo.T, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
                           extent=[-0.5, n_bins - 0.5, levels[-1] + half, levels[0] - half],
                           interpolation="nearest")  # fmt: skip
            _boundaries(ax)
            ax.set_title(title)
        row_axes[0].set_ylabel(f"{label}\nnormalized depth (0 = RPE, 1 = CSI)")
        fig.colorbar(im, ax=row_axes, shrink=0.8, label=unit)
    for ax in axes[-1]:
        ax.set_xlabel("bin")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _maps(maps, background, grid, path):
    top, bottom = _crop(grid)
    fig, axes = plt.subplots(len(maps), 1, figsize=(12, 4.2 * len(maps)), squeeze=False)
    for ax, (title, values, cmap, limits) in zip(axes[:, 0], maps):
        ax.imshow(background, cmap="gray")
        if limits is None:
            vmax = np.nanpercentile(np.abs(values), 99) if np.isfinite(values).any() else 1.0
            limits = (-vmax, vmax) if cmap == "RdBu_r" else (0, vmax)
        sc = ax.scatter(grid.xy[..., 0].ravel(), grid.xy[..., 1].ravel(), c=values.ravel(), s=6,
                        cmap=cmap, vmin=limits[0], vmax=limits[1])  # fmt: skip
        ax.set_ylim(bottom, top)
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def make_figures(out: Path, video_frames: np.ndarray, motion: ChoroidMotion, d: dict, pipeline_dct: np.ndarray,
                 n_cycles: int, n_bins: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    grid = motion.grid
    levels = grid.levels
    top, bottom = _crop(grid)
    p = d["peak_bin"]
    use = d["summary_columns"]  # column statistics (kymographs, profiles) over these only

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(video_frames[0], cmap="gray")
    ax.scatter(grid.points[:, 0], grid.points[:, 1], s=1, c=np.tile(levels, grid.shape[0]), cmap="viridis")
    ax.set_ylim(bottom, top)
    ax.set_title("tracked grid (color: normalized depth, 0 = RPE, 1 = CSI)")
    ax.set_axis_off()
    fig.savefig(out / "grid.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, n_cycles, figsize=(5 * n_cycles, 3.5), sharey=True, squeeze=False)
    for c, ax in enumerate(axes[0]):
        ax.plot(d["dct_seg"][c], "o-", ms=3, label="segmentation")
        ax.plot(pipeline_dct[c], "k-", lw=1, label="pipeline")
        ax.plot(d["dct_track_raw"][c], ".", color="tab:orange", alpha=0.6, label="grid tracking, raw")
        ax.plot(d["dct_track"][c], "-", color="tab:orange", label="grid tracking, harmonic fit")
        ax.set_title(f"cycle {c + 1}: p2p seg {np.ptp(d['dct_seg'][c]):.1f}, "
                     f"track {np.ptp(d['dct_track'][c]):.1f}, pipeline {np.ptp(pipeline_dct[c]):.1f} µm")  # fmt: skip
        ax.set_xlabel("bin")
    axes[0, 0].set_ylabel("ΔCT from bin 0 (µm)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "delta_ct.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    _kymographs(
        [("axial displacement from bin 0", d["fitted_um"][..., 1][:, :, use], d["median_um"][..., 1][:, use]),
         ("axial displacement relative to RPE", d["fitted_rel_um"][..., 1][:, :, use],
          d["median_rel_um"][..., 1][:, use])],
        levels, n_cycles, n_bins, "µm", out / "displacement_kymographs.png",
    )  # fmt: skip

    _maps(
        [("peak-to-peak axial motion relative to RPE (µm)", d["amplitude_um"], "magma", None),
         ("bin of largest |displacement|", d["peak_bin_map"], "twilight", (0, n_bins)),
         ("displacement reproducibility across cycles (SNR)", d["disp_snr"], "viridis", (0, 5))],
        video_frames[0], grid, out / "displacement_maps.png",
    )  # fmt: skip

    profiles = {
        "min eigenvalue (2D conditioning)": d["min_eig"][use],
        "axial gradient energy (1D conditioning)": d["axial_energy"][use],
        "rejected by forward-backward (%)": 100 * d["rejection"][use],
    }
    fig, axes = plt.subplots(1, len(profiles), figsize=(5 * len(profiles), 5), sharey=True)
    for ax, (title, values) in zip(axes, profiles.items()):
        q25, q50, q75 = np.nanpercentile(values, [25, 50, 75], axis=0)
        ax.fill_betweenx(levels, q25, q75, alpha=0.3)
        ax.plot(q50, levels)
        _boundaries(ax)
        ax.set_title(title)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("normalized depth (0 = RPE, 1 = CSI)")
    fig.savefig(out / "conditioning.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, n_cycles, figsize=(5 * n_cycles, 3.5), sharey=True, squeeze=False)
    for c, ax in enumerate(axes[0]):
        ax.plot(100 * d["whole_seg"][c], "o-", ms=3, label="ΔCT / CT, segmentation")
        ax.plot(100 * d["whole_track"][c], "-", label="ΔCT / CT, tracking")
        ax.plot(100 * d["mean_axial"][c], "--", label="mean local ε_yy")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"cycle {c + 1}")
        ax.set_xlabel("bin")
    axes[0, 0].set_ylabel("axial strain from bin 0 (%)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "strain_check.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    labels = {"axial": "axial ε_yy", "lateral": "lateral ε_xx", "area": "area change"}
    _kymographs(
        [(labels[k], motion.strain_fit[k][:, :, use], d["median_strain"][k][:, use]) for k in STRAIN_KEYS],
        levels, n_cycles, n_bins, "%", out / "strain_kymographs.png", scale=100.0, percentile=99,
    )

    fig, axes = plt.subplots(1, len(STRAIN_KEYS), figsize=(5 * len(STRAIN_KEYS), 6), sharey=True)
    for ax, key in zip(axes, STRAIN_KEYS):
        for c in range(n_cycles):
            ax.plot(100 * np.nanmedian(motion.strain_fit[key][c, p][use], axis=0), levels, lw=1, alpha=0.6,
                    label=f"cycle {c + 1}")  # fmt: skip
        q25, q50, q75 = np.nanpercentile(100 * d["median_strain"][key][p][use], [25, 50, 75], axis=0)
        ax.fill_betweenx(levels, q25, q75, color="k", alpha=0.15, label="columns IQR")
        ax.plot(q50, levels, color="k", lw=2, label="median of cycles")
        ax.axvline(0, color="gray", lw=0.8)
        _boundaries(ax)
        ax.set_title(labels[key])
        ax.set_xlabel("strain (%)")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("normalized depth (0 = RPE, 1 = CSI)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"strain at peak thickness (bin {p}) relative to bin 0")
    fig.savefig(out / "strain_profiles.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    _maps(
        [(f"{labels[k]} at bin {p} (%)", 100 * d["median_strain"][k][p], "RdBu_r", None) for k in STRAIN_KEYS]
        + [("axial strain reproducibility across cycles (SNR)", d["strain_snr"], "viridis", (0, 5))],
        video_frames[p], grid, out / "strain_maps.png",
    )


# --- Videos ----------------------------------------------------------------


def _lut(hex_colors):
    anchors = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in hex_colors], dtype=np.float32)
    positions = np.linspace(0, 1, len(anchors))
    samples = np.linspace(0, 1, 256)
    return np.stack([np.interp(samples, positions, anchors[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)


def _colorize(data, lut, vmin, vmax):
    normalized = np.clip((np.nan_to_num(data) - vmin) / (vmax - vmin), 0, 1)
    return lut[(normalized * 255).round().astype(np.uint8)]


def _write_video(frames, path: Path, fps: int) -> None:
    process = None
    try:
        for frame in frames:
            if process is None:
                h, w = frame.shape[:2]
                command = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                    "-threads", "1", str(path),
                ]  # fmt: skip
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
    except BrokenPipeError:
        pass
    _, stderr = process.communicate()
    if process.returncode:
        raise RuntimeError(stderr.decode())


def _dense(values: np.ndarray, grid, crop_mask: np.ndarray, top: int) -> np.ndarray:
    """Linear interpolation of ``(n_bins, n_cols, n_depth, k)`` grid values onto ``crop_mask`` pixels."""
    n_bins, k = values.shape[0], values.shape[-1]
    flat = values.reshape(n_bins, -1, k)
    valid = ~np.isnan(flat).any(axis=(0, 2))
    interpolator = LinearNDInterpolator(
        Delaunay(grid.points[valid]), flat[:, valid].transpose(1, 0, 2).reshape(valid.sum(), -1)
    )
    ys, xs = np.nonzero(crop_mask)
    dense = np.full((n_bins, *crop_mask.shape, k), np.nan, dtype=np.float32)
    dense[:, ys, xs] = interpolator(np.stack([xs, ys + top], axis=1)).reshape(-1, n_bins, k).transpose(1, 0, 2)
    return dense


def make_videos(out: Path, video_frames: np.ndarray, motion: ChoroidMotion, d: dict, n_cycles: int,
                n_bins: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    grid = motion.grid
    n_cols, n_depth = grid.shape
    top, bottom = _crop(grid)
    rdbu, magma = _lut(RDBU), _lut(MAGMA)
    separator = np.full((bottom - top, 6, 3), 255, dtype=np.uint8)
    shift, scale = 4, 16
    dy_limit = np.nanpercentile(np.abs(motion.fitted[..., 1]), 99)
    dy_limit = dy_limit if np.isfinite(dy_limit) and dy_limit > 0 else 1.0
    arrow_cols, arrow_levels = np.arange(0, n_cols, 4), np.arange(0, n_depth, 3)

    def fixed(xy):
        return int(round(xy[0] * scale)), int(round((xy[1] - top) * scale))

    def overlay_frames():
        for t in range(n_cycles * n_bins):
            c, b = divmod(t, n_bins)
            tracked = np.repeat(video_frames[t, top:bottom, :, None], 3, axis=2)
            arrows = tracked.copy()
            disp = motion.fitted[c, b]
            ok = ~np.isnan(disp).any(axis=-1)
            for i, k in zip(*np.nonzero(ok)):
                cv2.circle(tracked, fixed(grid.xy[i, k] + disp[i, k]), 2 * scale, (255, 210, 0), -1, cv2.LINE_AA, shift)
            for i in arrow_cols:
                for k in arrow_levels:
                    if not ok[i, k]:
                        continue
                    color = tuple(int(v) for v in rdbu[int(np.clip((disp[i, k, 1] / dy_limit + 1) / 2, 0, 1) * 255)])
                    end = grid.xy[i, k] + ARROW_GAIN * disp[i, k]
                    cv2.arrowedLine(arrows, fixed(grid.xy[i, k]), fixed(end), color, 2, cv2.LINE_AA, shift, 0.3)
            frame = np.hstack([tracked, separator, arrows])
            cv2.putText(frame, f"cycle {c + 1} bin {b:02d} | arrows x{ARROW_GAIN:g}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
            yield frame

    _write_video(overlay_frames(), out / "tracking_overlay.mp4", VIDEO_FPS)

    columns = np.arange(grid.common.shape[1])
    first = np.interp(columns, grid.cols, grid.xy[:, 0, 1])
    last = np.interp(columns, grid.cols, grid.xy[:, -1, 1])
    rows = np.arange(top, bottom)[:, None]
    crop_mask = (rows >= first) & (rows <= last)
    crop_mask[:, : grid.cols.min()] = False
    crop_mask[:, grid.cols.max() + 1 :] = False
    outside = ~crop_mask

    dense = _dense(d["median_um"], grid, crop_mask, top)
    magnitude = np.hypot(dense[..., 0], dense[..., 1])
    signed_limit = np.nanpercentile(np.abs(dense), 99.5)
    magnitude_limit = np.nanpercentile(magnitude, 99.5)

    def displacement_frames():
        for b in range(n_bins):
            background = np.repeat(video_frames[b, top:bottom, :, None], 3, axis=2) // 2
            panels = [
                _colorize(dense[b, ..., 0], rdbu, -signed_limit, signed_limit),
                _colorize(dense[b, ..., 1], rdbu, -signed_limit, signed_limit),
                _colorize(magnitude[b], magma, 0, magnitude_limit),
            ]
            for panel in panels:
                panel[outside] = background[outside]
            frame = np.hstack([panels[0], separator, panels[1], separator, panels[2]])
            cv2.putText(frame, f"bin {b:02d} | x, y ±{signed_limit:.1f} um | |u| 0-{magnitude_limit:.1f} um",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
            yield frame

    _write_video(displacement_frames(), out / "dense_displacement.mp4", VIDEO_FPS)

    strain = _dense(np.stack([d["median_strain"]["axial"], d["median_strain"]["area"]], axis=-1), grid, crop_mask, top)
    limits = [np.nanpercentile(np.abs(strain[..., i]), 99) for i in range(2)]

    def strain_frames():
        for b in range(n_bins):
            gray = np.repeat(video_frames[b, top:bottom, :, None], 3, axis=2)
            panels = [gray.copy()]
            for i, limit in enumerate(limits):
                panel = _colorize(strain[b, ..., i], rdbu, -limit, limit)
                panel[outside] = gray[outside] // 2
                panels.append(panel)
            frame = np.hstack([panels[0], separator, panels[1], separator, panels[2]])
            cv2.putText(frame, f"bin {b:02d} | axial ±{100 * limits[0]:.1f}% | area ±{100 * limits[1]:.1f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
            yield frame

    _write_video(strain_frames(), out / "strain.mp4", VIDEO_FPS)


# --- One video -------------------------------------------------------------


def process_video(video: str, kind: str, root: Path, out_root: Path, config: ChoroidGridConfig,
                  figures: bool, videos: bool) -> dict:
    start = time.perf_counter()
    warnings.simplefilter("ignore", RuntimeWarning)
    out = out_root / video

    measure = pd.read_pickle(root / "measures" / video / "measure.pkl")
    n_cycles, n_bins = int(measure.n_cycle), int(measure.n_bins)
    frames = np.ascontiguousarray(read_gray(root / "one_cycle" / video / "one_cycle.mkv"), dtype=np.uint8)
    masks = load_mask(root / "measures" / video / "segmented_cycles.npz")
    if frames.shape != masks.shape or frames.shape[0] != n_cycles * n_bins:
        raise ValueError(f"frames {frames.shape}, masks {masks.shape}, {n_cycles}×{n_bins} bins")

    motion = track_choroid(frames, masks, n_cycles, n_bins, config)
    d = derive(motion, frames, masks, n_cycles, n_bins, config)
    pipeline_dct = pipeline_delta_ct(root, video, masks, n_cycles, n_bins)

    out.mkdir(parents=True, exist_ok=True)
    save_arrays(out / "analysis.npz", motion, d, pipeline_dct)
    errors = []
    if figures:
        try:
            make_figures(out / "figures", frames, motion, d, pipeline_dct, n_cycles, n_bins)
        except Exception as e:  # noqa: BLE001
            errors.append(f"figures: {type(e).__name__}: {e}")
    if videos:
        try:
            make_videos(out / "videos", frames, motion, d, n_cycles, n_bins)
        except Exception as e:  # noqa: BLE001
            errors.append(f"videos: {type(e).__name__}: {e}")

    summary = summarize(video, kind, measure, motion, d, pipeline_dct, time.perf_counter() - start)
    summary["errors"] = "; ".join(errors)
    summary["config"] = asdict(config)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _worker_init():
    cv2.setNumThreads(1)


def _run_one(args):
    video, kind, root, out_root, config, figures, videos = args
    try:
        return video, process_video(video, kind, root, out_root, config, figures, videos), None
    except Exception:  # noqa: BLE001
        return video, None, traceback.format_exc()


def collect_summaries(out_root: Path) -> pd.DataFrame:
    rows = []
    for path in out_root.rglob("summary.json"):
        row = json.loads(path.read_text())
        row.pop("config", None)
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("video").reset_index(drop=True)
    table.to_csv(out_root / "summary.csv", index=False)
    return table


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=ROOT_CARDIAC_PIPELINE, help="Cohort run folder.")
    p.add_argument("--output-name", default="choroid_motion", help="Output folder under --root.")
    p.add_argument("--kinds", nargs="+", choices=list(PLEX_KINDS), default=list(PLEX_KINDS))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--no-videos", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Redo videos that already have a summary.json.")
    p.add_argument("--limit", type=int, default=None, help="Process at most N videos.")
    defaults = ChoroidGridConfig()
    for name in ("col_step", "n_depth", "n_extra", "lk_window_x", "lk_window_y", "lk_levels"):
        p.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name))
    return p.parse_args()


def main():
    args = parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    out_root = args.root / args.output_name
    logger = setup_logging("choroid_motion", out_root / "logs" / "choroid_motion.log")
    config = ChoroidGridConfig(
        col_step=args.col_step, n_depth=args.n_depth, n_extra=args.n_extra,
        lk_window_x=args.lk_window_x, lk_window_y=args.lk_window_y, lk_levels=args.lk_levels,
    )  # fmt: skip

    table = list_videos(args.root, args.kinds)
    if not args.overwrite:
        done = [(out_root / v / "summary.json").exists() for v in table["video"]]
        table = table[~np.array(done, dtype=bool)]
    if args.limit:
        table = table.head(args.limit)
    logger.info(
        f"choroid motion | root {args.root} | out {out_root} | kinds {' '.join(args.kinds)} | "
        f"{len(table)} videos | workers {args.workers} | figures {not args.no_figures} | "
        f"videos {not args.no_videos} | config {asdict(config)}"
    )

    jobs = [
        (row.video, row.kind, args.root, out_root, config, not args.no_figures, not args.no_videos)
        for row in table.itertuples()
    ]
    n_ok = n_fail = 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_worker_init) as pool:
        futures = [pool.submit(_run_one, job) for job in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Videos"):
            video, summary, error = future.result()
            if error:
                n_fail += 1
                logger.error(f"FAILED {video}\n{error}")
            else:
                n_ok += 1
                logger.info(
                    f"{video} | {summary['elapsed_s']:.0f}s | ΔCT p2p track {summary['dct_track_p2p_um']} µm, "
                    f"pipeline {summary['dct_pipeline_p2p_um']} µm"
                    + (f" | {summary['errors']}" if summary["errors"] else "")
                )

    summary_table = collect_summaries(out_root)
    logger.info(f"Done: {n_ok} written, {n_fail} failed. {len(summary_table)} rows in {out_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
