"""Cardiac rate from frame recurrence, for every video of a SiNC run.

An independent estimate to evaluate SiNC against. For each video that has a
SiNC ``measure.pkl``, the registered frames are read from the registration
cache, encoded with the choroid segmentation encoder, and the rate is taken from
the recurrence of similar frames (``RecurrenceRateEstimator``).

One row per video is appended to ``results.csv`` as soon as it is done, so the
run can be stopped and resumed. The histogram and comb score of each video go to
``curves/<video>/recurrence.npz``, and the uniform-grid encoder features to
``features/<video>/features.npz`` (see ``load_features``), so the rate can be
re-estimated with another ``RecurrenceConfig`` without encoding again.

    python -m ocularrigidity.scripts.pulsation.recurrence_hr \
        --sinc-run /media/clement/HD/Santiago/OcularRigidity/FullPipeline-SINC-PlexAll-SegFormerB2
"""

import argparse
import os
import pickle
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ocularrigidity.consts import (
    OUTPUT_ROOT,
    ROOT_DATA_MNT,
)
from ocularrigidity.motion.pulsation.rate import (
    RecurrenceConfig,
    RecurrenceRateEstimator,
)
from ocularrigidity.motion.pulsation.traces import UniformTraceConfig
from ocularrigidity.motion.pulsation.traces.pixel import DeepEncodedFeaturesTraceSource
from ocularrigidity.motion.video_timeline_aligner import TimeUnits, VideoTimelineAligner
from ocularrigidity.pipeline_config import REGISTRATION
from ocularrigidity.registration.registration_engine import (
    VideoRegistrator,
    read_cache_payload,
)
from ocularrigidity.segmentation.utils import get_choroid_segmentation_model

DEFAULT_SINC_RUN = OUTPUT_ROOT / "FullPipeline-SINC-PlexAll-SegFormerB2"
DEFAULT_SEGREG = OUTPUT_ROOT / "SegRegPlexAll-SegFormerB2"


COLUMNS = [
    "video", "status", "rec_bpm", "sinc_bpm", "period_s", "prominence", "rec_confidence",
    "sinc_confidence", "n_segments", "analysed_s", "gap_fraction", "sinc_gap_fraction",
    "fs", "n_frames", "grid", "feature_level", "octave_switched", "timestamps", "runtime_s",
    "notes", "error", "sinc_error",
]


def iter_sinc_videos(measures_root: Path) -> Iterator[str]:
    """Videos with a SiNC measure, as paths relative to ``measures_root``."""
    for dirpath, _, filenames in os.walk(measures_root):
        if "measure.pkl" in filenames:
            yield Path(dirpath).relative_to(measures_root).as_posix()


def read_sinc(measure_path: Path) -> dict:
    with open(measure_path, "rb") as f:
        m = pickle.load(f)
    return {
        "sinc_bpm": float(m.cardiac_freq) * 60.0,
        "sinc_confidence": m.confidence,
        "sinc_gap_fraction": float(np.mean(m.gap_mask)),
        "sinc_timestamps": np.asarray(m.timestamps_seconds, float),
    }


def save_features(path: Path, traces) -> None:
    """Kept rows of the uniform-grid features, centred per feature and stored as
    float16 (the mean is kept apart so the small cardiac changes survive)."""
    values = traces.values.astype(np.float32)
    mean = values.mean(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        centred=(values - mean).astype(np.float16),
        mean=mean,
        kept_mask=traces.kept_mask,
        uniform_time=traces.uniform_time,
    )


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """``(x, uniform_time, fs)`` for ``RecurrenceRateEstimator.estimate_array``."""
    z = np.load(path)
    t = z["uniform_time"]
    x = np.full((len(t), z["mean"].shape[0]), np.nan, np.float32)
    x[z["kept_mask"]] = z["centred"].astype(np.float32) + z["mean"]
    return x, t, 1.0 / float(t[1] - t[0])


def load_video(video: str, measures_root: Path, cache_dir: Path) -> dict:
    """Everything one video needs from disk. Runs in the prefetch thread."""
    out = {"video": video}
    try:
        out.update(read_sinc(measures_root / video / "measure.pkl"))
    except Exception as e:
        out["sinc_error"] = f"{type(e).__name__}: {e}"
    out["payload"] = read_cache_payload(cache_dir, Path(video), REGISTRATION)
    return out


def process(loaded: dict, model, cache_dir: Path, grid, feature_level: int, rec_config: RecurrenceConfig,
            device: str, features_path: Optional[Path]):
    video = loaded["video"]
    registrator = VideoRegistrator(
        video=video,
        root_data=ROOT_DATA_MNT,
        root_masks=cache_dir / "masks",
        config=REGISTRATION,
        cache_dir=cache_dir,
        verbose=False,
    )
    registrator.prime_from_cache(loaded["payload"])
    ts_path = ROOT_DATA_MNT / video / "timestamp.txt"
    if ts_path.exists() or "sinc_timestamps" not in loaded:
        aligner = VideoTimelineAligner(registrator, ts_path)
        ts_source = "timestamp.txt"
    else:
        # SiNC stored them already trimmed; pad so the aligner's trimming lands on the same frames.
        ts = loaded["sinc_timestamps"]
        ts = np.r_[np.full(registrator.skip_first_n_frames, ts[0] - 1.0), ts,
                   np.full(registrator.drop_last_n_frames, ts[-1] + 1.0)]
        aligner = VideoTimelineAligner(registrator, ts, units_in_timestamps=TimeUnits.SECONDS)
        ts_source = "sinc_measure"
    source = DeepEncodedFeaturesTraceSource(
        model,
        registrator,
        aligner,
        config=UniformTraceConfig(verbose=False),
        device=device,
        grid=grid,
        feature_level=feature_level,
    )
    traces = source.traces
    if features_path is not None:
        save_features(features_path, traces)
    estimate = RecurrenceRateEstimator(rec_config).estimate(traces)
    row = {
        "rec_bpm": estimate.bpm,
        "rec_confidence": estimate.confidence,
        "fs": traces.fs,
        "n_frames": len(traces.timestamps_seconds),
        "gap_fraction": float(np.mean(traces.gap_mask)),
        "notes": " | ".join(estimate.notes),
        "timestamps": ts_source,
    }
    d = estimate.diagnostics
    for key in ("period_s", "prominence", "octave_switched", "n_segments", "analysed_s"):
        row[key] = d.get(key, np.nan)
    curves = {k: d[k] for k in ("hist_centers", "hist", "hist_background", "periods", "comb_score") if k in d}
    return row, curves


def main(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sinc-run", type=Path, default=DEFAULT_SINC_RUN,
                        help="SiNC run folder holding measures/<video>/measure.pkl")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_SEGREG,
                        help="registration cache the SiNC run used (registered_frames/, registered_masks/)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default: <sinc-run>/recurrence_hr_<grid>_L<level>_v2)")
    parser.add_argument("--grid", type=int, nargs=2, default=(8, 8),
                        help="spatial pooling grid of the encoder features")
    parser.add_argument("--feature-level", type=int, default=-3,
                        help="encoder pyramid level the features are taken from")
    parser.add_argument("--no-features", action="store_true",
                        help="do not save the encoder features (about 100 MB per video)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    measures_root = args.sinc_run / "measures"
    grid = tuple(args.grid)
    out_dir = args.out or args.sinc_run / f"recurrence_hr_{grid[0]}x{grid[1]}_L{args.feature_level}_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "results.csv"

    done = set()
    if results_csv.exists():
        previous = pd.read_csv(results_csv, usecols=["video", "status"])
        done = set(previous.loc[previous["status"] != "error", "video"].astype(str))

    videos = (v for v in iter_sinc_videos(measures_root) if v not in done)
    if args.limit is not None:
        videos = (v for _, v in zip(range(args.limit), videos))

    model = get_choroid_segmentation_model().to(args.device)
    rec_config = RecurrenceConfig()

    with ThreadPoolExecutor(max_workers=1) as pool:
        next_video = next(videos, None)
        future = pool.submit(load_video, next_video, measures_root, args.cache_dir) if next_video else None
        bar = tqdm(desc="recurrence HR", unit="video")
        while future is not None:
            loaded = future.result()
            next_video = next(videos, None)
            future = pool.submit(load_video, next_video, measures_root, args.cache_dir) if next_video else None

            video = loaded["video"]
            row = {"video": video, "grid": f"{grid[0]}x{grid[1]}", "feature_level": args.feature_level}
            row.update({k: loaded.get(k) for k in ("sinc_bpm", "sinc_confidence", "sinc_gap_fraction", "sinc_error")})
            t0 = time.time()
            if loaded["payload"] is None:
                row["status"] = "no_registration_cache"
            else:
                try:
                    features_path = None if args.no_features else out_dir / "features" / video / "features.npz"
                    result, curves = process(loaded, model, args.cache_dir, grid, args.feature_level, rec_config,
                                             args.device, features_path)
                    row.update(result)
                    row["status"] = "ok"
                    curve_dir = out_dir / "curves" / video
                    curve_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(curve_dir / "recurrence.npz", **curves)
                except Exception as e:
                    row["status"] = "error"
                    row["error"] = f"{type(e).__name__}: {e}"
                    tqdm.write(f"{video}: {row['error']}\n{traceback.format_exc()}")
            row["runtime_s"] = round(time.time() - t0, 1)
            del loaded

            pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
                results_csv, mode="a", header=not results_csv.exists(), index=False
            )
            if row["status"] == "ok":
                bar.set_postfix_str(f"rec={row['rec_bpm']:.1f} sinc={row.get('sinc_bpm') or float('nan'):.1f}")
            bar.update()
        bar.close()


if __name__ == "__main__":
    main()
