"""Multi-location B-scan movies (the custom 'B-scan movie_multiloc' galvo tables).

Each position goes through the cohort chain like one B-scan movie, cached under ``<cache_root>/pos_XX``.
Frames are sorted by time within a position only: tracking rescans sit in their position's slot.
"""

from __future__ import annotations

import json
import pickle
import re
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ocularrigidity.consts import SEGMENTATION_REVISION
from ocularrigidity.data.compression import read_gray
from ocularrigidity.data.io import load_mask, save_mask
from ocularrigidity.motion.pipeline_results import CardiacPipelineResults
from ocularrigidity.motion.pulsation.pipeline import run_composed_pipeline
from ocularrigidity.pipeline_config import PULSATION, REGISTRATION
from ocularrigidity.registration.fused import segment_and_register
from ocularrigidity.registration.registration_engine import VideoRegistrator, cache_is_valid
from ocularrigidity.motion.tracking.displacement import extract_displacement
from ocularrigidity.segmentation.postprocess.temporal_smoothing import postprocess_cycles
from ocularrigidity.segmentation.utils import get_model, get_registration_model, write_cycle_mask
from ocularrigidity.motion.pipeline_results import write_fold_outputs
from ocularrigidity.segmentation.inference import infer
from enum import Enum, auto
import warnings

STAGES = ("register", "fold", "cycles", "displacement")
LINE_RATE_HZ = 100_000
FRAME_ELEMENTS = 1045  # galvo elements of one 1024 A-scan frame of the source table (run-up + line)
# Uniform grid the pulse chain resamples every position to: the PLEX cohort rate SiNC was trained
# at (PLEX_FS of scripts/pulsation/spectralis.py). Its convolutions are sized in samples, so the
# _SLOW formats (~48 fps) would otherwise reach it at half the cohort rate, outside its training.
SINC_FS = 87.6


class AcquisitionFormat(Enum):
    PARALLEL_8 = auto()
    RADIAL_8 = auto()
    PARALLEL_8_SLOW = auto()
    RADIAL_8_SLOW = auto()


# layout of each format, as generated in create_pattern.ipynb (macula8 / onh8, _slow2)
FORMATS = {
    AcquisitionFormat.PARALLEL_8: dict(n_pos=8, per_pos=375, layout="parallel", slowdown=1),
    AcquisitionFormat.RADIAL_8: dict(n_pos=8, per_pos=375, layout="radial", slowdown=1),
    AcquisitionFormat.PARALLEL_8_SLOW: dict(n_pos=8, per_pos=375, layout="parallel", slowdown=2),
    AcquisitionFormat.RADIAL_8_SLOW: dict(n_pos=8, per_pos=375, layout="radial", slowdown=2),
}


@dataclass
class MultiLocAcquisition:
    """Layout of one multi-location acquisition (defaults: 10 x 300 parallel over 6 mm).
    ``fmt`` overrides n_pos / per_pos / layout / slowdown."""

    root: Path
    fmt: AcquisitionFormat | None = None
    n_pos: int = 10
    per_pos: int = 300
    layout: str = "parallel"  # "parallel": Y offsets over slow_extent_mm; "radial": k * 180 / n_pos deg
    slowdown: float = 1  # frame period / source frame period (unrecorded return sweep)
    first: int = 2  # first cube frame of the table
    target_fs: float | None = SINC_FS  # pulse-chain grid (Hz); None: each position's own frame rate
    slow_extent_mm: float = 6.0  # parallel only: Y offsets span +extent/2 (top) .. -extent/2
    skip_first: int = 5  # frames dropped (by time) at the start of each position: galvo settling
    cache_root: Path | None = None

    def __post_init__(self):
        self.root = Path(self.root)
        if self.fmt is not None:
            for name, value in FORMATS[self.fmt].items():
                setattr(self, name, value)
        assert self.layout in ("parallel", "radial")
        depth, n_ascans, n_frames = map(int, re.findall(r"\((\d+)x(\d+)x(\d+)\)", self.root.name)[-1])
        self.shape = (n_frames, n_ascans, depth)  # cube.bin layout: (frame, A-scan, depth)
        assert self.first + self.n_pos * self.per_pos <= n_frames, "table layout does not fit the cube"
        if self.cache_root is None:
            self.cache_root = self.root.parent / "cache" / self.root.name
        self.cache_root = Path(self.cache_root)
        self._cube = None
        self._t_us = None
        self.check_frame_period()

    @property
    def slow_mm(self) -> np.ndarray:
        """Slow-axis offset of each position (0 for radial)."""
        if self.layout == "radial":
            return np.zeros(self.n_pos)
        half = self.slow_extent_mm / 2
        return np.linspace(half, -half, self.n_pos)

    @property
    def angle_deg(self) -> np.ndarray:
        """Rotation of each position's B-scan (0 for parallel)."""
        if self.layout == "parallel":
            return np.zeros(self.n_pos)
        return 180 * np.arange(self.n_pos) / self.n_pos

    def label(self, k: int) -> str:
        return f"{self.angle_deg[k]:.1f}°" if self.layout == "radial" else f"{self.slow_mm[k]:+.2f} mm"

    @property
    def nominal_frame_s(self) -> float:
        return self.slowdown * FRAME_ELEMENTS / LINE_RATE_HZ

    def check_frame_period(self, tol: float = 0.2) -> float:
        """Median frame interval (s) within the positions; warns if it is not the table's nominal one
        (e.g. a _slow table whose unrecorded sweep the machine ignored)."""
        dt = np.concatenate([np.diff(np.sort(self.t_us[self.table_indices(k)])) for k in range(self.n_pos)])
        period = float(np.median(dt)) * 1e-6
        if abs(period / self.nominal_frame_s - 1) > tol:
            warnings.warn(f"{self.root.name}: frame period {period * 1e3:.2f} ms, expected "
                          f"{self.nominal_frame_s * 1e3:.2f} ms for {self.fmt or self.layout} (slowdown {self.slowdown:g})")
        return period

    @property
    def cube(self) -> np.memmap:
        if self._cube is None:
            self._cube = np.memmap(self.root / "cube.bin", dtype=np.uint8, mode="r", shape=self.shape)
        return self._cube

    @property
    def t_us(self) -> np.ndarray:
        if self._t_us is None:
            self._t_us = np.fromfile(self.root / "timestamp.bin", dtype="<u8").astype(np.int64)
        return self._t_us

    def table_indices(self, k: int) -> np.ndarray:
        return np.arange(self.first + k * self.per_pos, self.first + (k + 1) * self.per_pos)

    def position(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Frames of position k sorted by acquisition time, (T, depth, A-scans) uint8, and their µs timestamps."""
        idx = self.table_indices(k)
        order = idx[np.argsort(self.t_us[idx])]
        frames = np.ascontiguousarray(self.cube[order].transpose(0, 2, 1))  # model orientation (1536, 1024)
        return frames, self.t_us[order]

    def registration_config(self):
        return replace(
            REGISTRATION,
            skip_first_n_frames=self.skip_first,
            drop_last_n_frames=0,
        )

    def video_id(self, k: int) -> Path:
        return Path(f"pos_{k:02d}")

    def pos_dir(self, k: int) -> Path:
        d = self.cache_root / self.video_id(k)
        d.mkdir(parents=True, exist_ok=True)
        return d


@dataclass
class PositionResult:
    k: int
    slow_mm: float
    fold: CardiacPipelineResults  # phase, cardiac rate, stage configs (measure.pkl, without frames)
    cycles: np.ndarray  # (n_bins, depth, A-scans) uint8, one folded cardiac cycle (one_cycle.mkv)
    cycle_masks: np.ndarray  # (n_bins, depth, A-scans) bool, choroid per bin
    displacement: np.ndarray  # (n_bins, N, 2) boundary displacement (x, y) px vs bin 0
    ref_coords: np.ndarray  # (N, 2) boundary points (x, y) in bin 0
    deltaA: np.ndarray  # choroid area change along the cycle
    minA: float


def model_revisions() -> dict[str, str | None]:
    """Hub revisions of the three models the chain runs, as run_cohort.py loads them."""
    return dict(
        segmentation=SEGMENTATION_REVISION,
        registration=REGISTRATION.registrator_revision,
        sinc=PULSATION.sinc_revision,  # loaded by the pulse chain itself (load_sinc_module)
    )


def load_models(device: str = "cuda"):
    """(segmentation, registration) models from the Hub, exactly as run_cohort.py loads them."""
    seg_model = get_model(device)
    reg_model = get_registration_model(REGISTRATION.registrator_revision).to(device)
    print("Models from the Hub:", ", ".join(f"{k} {v}" for k, v in model_revisions().items()))
    return seg_model, reg_model


def registrator_for(acq: MultiLocAcquisition, k: int, verbose: bool = False) -> VideoRegistrator:
    """A registrator bound to position k's cache (loads from it on first access)."""
    return VideoRegistrator(
        video=acq.video_id(k), config=acq.registration_config(), cache_dir=acq.cache_root, verbose=verbose
    )


def _register(acq, k, seg_model, reg_model, overwrite, verbose: bool = False) -> VideoRegistrator:
    cfg = acq.registration_config()
    reg = registrator_for(acq, k, verbose)
    if not overwrite and cache_is_valid(acq.cache_root, acq.video_id(k), cfg):
        return reg  # registered frames / masks / transform are read from the cache lazily
    frames, _ = acq.position(k)
    end = None if cfg.drop_last_n_frames == 0 else -cfg.drop_last_n_frames  # same trim as the aligner's timestamps
    result = segment_and_register(frames[cfg.skip_first_n_frames : end], seg_model, reg_model, cfg, verbose=verbose)
    reg.prime_from_result(
        result.registered_frames, result.registered_masks, result.transform, raw_masks=result.raw_masks
    )
    reg.flush_cache()
    save_mask(result.raw_masks, acq.pos_dir(k) / "raw_mask.npz")
    torch.cuda.empty_cache()
    return reg


def process_position(
    acq: MultiLocAcquisition,
    k: int,
    seg_model=None,
    reg_model=None,
    expected_bpm: float | None = None,
    overwrite: tuple[str, ...] = (),
    batch_size: int = 8,
    max_column_hole_frac: float = 0.05,
    verbose: bool = False,
) -> PositionResult:
    """Run (or load from cache) every stage for position k. ``overwrite`` names stages to recompute;
    recomputing a stage also recomputes the ones after it.

    ``max_column_hole_frac``: A-scans with no choroid in at least this fraction of frames are dropped
    from the thickness traces. The cohort keeps 1.0 (drop only always-empty columns), but a line through
    the optic nerve head has a jittering hole that is empty in most frames, not all; kept, it puts a
    hole in every frame and the trace source masks the whole video.

    ``seg_model`` / ``reg_model``: from :func:`load_models` (loaded here if None). Outputs cached with
    other model revisions (``models.json`` of the position) are recomputed from the registration on.

    ``verbose``: one line per stage (computed or loaded from the cache, with its duration), plus the
    progress output of the registration and of the pulse chain."""
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        nonlocal t0
        if verbose:
            print(f"  pos {k} ({acq.label(k)}) {msg} [{time.perf_counter() - t0:.1f} s]", flush=True)
        t0 = time.perf_counter()

    if seg_model is None or reg_model is None:
        seg_model, reg_model = load_models()
    d = acq.pos_dir(k)
    stamp = d / "models.json"
    if not stamp.exists() or json.loads(stamp.read_text()) != model_revisions():
        overwrite = tuple(overwrite) + ("register",)  # registration cache only tracks the registration model
        if stamp.exists():
            log(f"cached with other models {json.loads(stamp.read_text())}: recomputing everything")
    redo = set()
    for s in STAGES:  # a recomputed stage invalidates everything downstream
        if s in overwrite or redo:
            redo.add(s)

    # 1. registration ------------------------------------------------------------------------
    reg = None
    one_cycle_path, measure_path = d / "one_cycle.mkv", d / "measure.pkl"  # as the cohort writes them
    if "register" in redo or not cache_is_valid(acq.cache_root, acq.video_id(k), acq.registration_config()):
        reg = _register(acq, k, seg_model, reg_model, overwrite=True, verbose=verbose)
        redo |= {"fold", "cycles", "displacement"}
        log("1. registered")
    else:
        log("1. registration: cached")

    # 2. pulse chain + one-cycle fold ----------------------------------------------------------
    if "fold" in redo or not (one_cycle_path.exists() and measure_path.exists()):
        reg = reg or registrator_for(acq, k, verbose)
        stage_configs, fold_config = PULSATION.chain_for_video(expected_bpm=expected_bpm, verbose=verbose)

        fold_config = replace(fold_config, n_cycle=1)
        stage_configs["trace"] = replace(stage_configs["trace"], max_column_hole_frac=max_column_hole_frac)
        if stage_configs.get("anchor") is not None:  # one anchor segment, matching the single cycle
            stage_configs["anchor"] = replace(stage_configs["anchor"], n_segments=1)
        _, t_us = acq.position(k)  # full timestamps: the aligner applies skip_first itself
        fold = run_composed_pipeline(
            video_relpath=str(acq.video_id(k)),
            root_masks=None,
            root_data=None,
            timestamps_path=t_us,
            stage_configs=stage_configs,
            fold_config=fold_config,
            registration_config=acq.registration_config(),
            compute_n_cycle_video=True,
            registrator=reg,
            verbose=verbose,
            target_fs=acq.target_fs,
        )
        write_fold_outputs(fold, one_cycle_path, measure_path, PULSATION.output_fps)
        redo |= {"cycles", "displacement"}
        log(f"2. pulse chain + fold: {fold.cardiac_bpm:.1f} bpm")
    else:
        log("2. pulse chain + fold: cached")
    cycles = read_gray(one_cycle_path)
    fold = CardiacPipelineResults.load(measure_path) 

    # 3. cycle segmentation ---------------------------------------------------------------------
    mask_path = d / "segmented_cycles.npz"  # + segmented_cycles preview mp4, as the cohort writes it
    if "cycles" in redo or not mask_path.exists():
        raw = infer(seg_model, cycles, batch_size=batch_size, device="cuda:0", post_process=False)
        cycle_masks = postprocess_cycles(
            np.asarray(raw), fold.cardiac_freq, fold.n_cycle,
            keep_largest_cc=acq.registration_config().keep_largest_cc,  # off, as for the registered masks
        )
        write_cycle_mask(cycle_masks, mask_path)
        redo.add("displacement")
        log("3. cycle segmentation")
    else:
        cycle_masks = load_mask(mask_path)
        log("3. cycle segmentation: cached")

    # 4. boundary displacement (deltaA) ---------------------------------------------------------
    disp_path = d / "displacement.pkl"
    if "displacement" in redo or not disp_path.exists():
        deltaA, minA, disp, ref = extract_displacement(video=cycles, mask=cycle_masks, N_cycles=fold.n_cycle)
        out = dict(deltaA=deltaA[0], minA=minA[0], displacement=disp[0], ref_coords=ref[0])
        with open(disp_path, "wb") as f:
            pickle.dump(out, f)
        log("4. displacement")
    else:
        with open(disp_path, "rb") as f:
            out = pickle.load(f)
        log("4. displacement: cached")
    stamp.write_text(json.dumps(model_revisions()))

    return PositionResult(
        k=k,
        slow_mm=float(acq.slow_mm[k]),
        fold=fold,
        cycles=cycles,
        cycle_masks=cycle_masks,
        displacement=np.asarray(out["displacement"]),
        ref_coords=np.asarray(out["ref_coords"]),
        deltaA=np.asarray(out["deltaA"]),
        minA=out["minA"],
    )


def process_all(
    acq, seg_model=None, reg_model=None, expected_bpm=None, overwrite=(), positions=None, verbose=False, **kwargs
) -> list[PositionResult]:
    """Every position in turn; a position whose chain fails is reported and skipped (with its
    traceback when ``verbose``)."""
    if seg_model is None or reg_model is None:
        seg_model, reg_model = load_models()
    results = []
    for k in positions if positions is not None else range(acq.n_pos):
        try:
            r = process_position(
                acq, k, seg_model, reg_model, expected_bpm=expected_bpm, overwrite=overwrite, verbose=verbose, **kwargs
            )
        except Exception as e:
            print(f"pos {k} ({acq.label(k)}): FAILED, {type(e).__name__}: {e}")
            if verbose:
                traceback.print_exc()
            continue
        # the max is dominated by a few points sliding along the boundary at the frame edges: robust stats
        peak_disp = np.nanmax(np.linalg.norm(r.displacement, axis=-1), axis=0)  # per boundary point, over the cycle
        print(
            f"pos {k} ({acq.label(k)}): {r.fold.cardiac_bpm:.1f} bpm, {len(r.cycles)} bins, "
            f"|disp| median {np.nanmedian(peak_disp):.2f} / p99 {np.nanpercentile(peak_disp, 99):.2f} px, "
            f"{int((peak_disp > 10).sum())}/{len(peak_disp)} points > 10 px"
        )
        results.append(r)
    return results


def mosaic(videos, n_cols=5, step=2, border=4, labels=None) -> np.ndarray:
    """Tile N equal-length videos (N, T, H, W) into one (T, rows*h, cols*w) uint8 video."""
    videos = np.asarray(videos)
    n, T = videos.shape[:2]
    tiles = videos[:, :, ::step, ::step]
    h, w = tiles.shape[2:]
    n_rows = int(np.ceil(n / n_cols))
    out = np.full((T, n_rows * (h + border) - border, n_cols * (w + border) - border), 255, np.uint8)
    for k in range(n):
        r, c = divmod(k, n_cols)
        out[:, r * (h + border) : r * (h + border) + h, c * (w + border) : c * (w + border) + w] = tiles[k]
    if labels is not None:
        overlay = Image.new("L", out.shape[:0:-1], 0)
        draw = ImageDraw.Draw(overlay)
        for k, lab in enumerate(labels):
            r, c = divmod(k, n_cols)
            draw.text((c * (w + border) + 10, r * (h + border) + 10), lab, fill=255)
        out[:, np.asarray(overlay) > 0] = 255
    return out
