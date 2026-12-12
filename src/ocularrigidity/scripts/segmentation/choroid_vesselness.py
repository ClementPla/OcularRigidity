"""Choroid vessels (lumen, cores, centerlines, directions) of every PLEX OCTA volume of the database.

The volumes are the ``Plex OCTA Macula`` and ``Plex OCTA ONH`` entries of the measurements database
(all 6x6 mm). Writes ``<out>/<patient>/<date>/<scan>/<eye>/vesselness.npz`` on the axially
registered volume's rows: row ``y`` of B-scan ``t`` is index ``y - row0`` and source row
``y + dy[t]``. Existing outputs are skipped unless ``--overwrite``. The next volume is read while
the current one is computed, and the outputs are written in the background.

    python -m ocularrigidity.scripts.segmentation.choroid_vesselness
    python -m ocularrigidity.scripts.segmentation.choroid_vesselness --kinds macula --limit 5
    # two GPUs
    CUDA_VISIBLE_DEVICES=0 python -m ... --num-shards 2 --shard 0
    CUDA_VISIBLE_DEVICES=1 python -m ... --num-shards 2 --shard 1
"""

import sys
import types

# PyTorch's tensorboard writer (imported by MONAI) loads TensorFlow when it is
# installed, which is slow and floods the log. This module is tensorboard's
# own switch to its TensorFlow stub.
sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("notf"))

import argparse  # noqa: E402
import json  # noqa: E402
import sqlite3  # noqa: E402
import time  # noqa: E402
from concurrent.futures import Future, ThreadPoolExecutor  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from ocularrigidity.consts import (  # noqa: E402
    AXIAL_PIXEL_SIZE_MM,
    MEASUREMENTS_PATH,
    OUTPUT_ROOT,
    ROOT_DATA_MNT,
)
from ocularrigidity.data.io import load_octa  # noqa: E402
from ocularrigidity.pipeline_config import REGISTRATION  # noqa: E402
from ocularrigidity.registration.deep_learning.models.losses import warp  # noqa: E402
from ocularrigidity.registration.fused import segment_and_register  # noqa: E402
from ocularrigidity.scripts._logging import setup_logging  # noqa: E402
from ocularrigidity.segmentation.utils import get_model, get_registration_model  # noqa: E402
from ocularrigidity.segmentation.vessels.choroid3d import (  # noqa: E402
    ChoroidVesselnessConfig,
    choroid_vessel_lumen,
)
from ocularrigidity.segmentation.vessels.enface import boundaries_from_masks  # noqa: E402

OUTPUT_NAME = "vesselness.npz"
DEFAULT_OUT = OUTPUT_ROOT / "ChoroidalVesselness"
# Database MeasureName of each kind of OCTA volume
OCTA_KINDS = {
    "macula": "Plex OCTA Macula",
    "onh": "Plex OCTA ONH",
}
SCAN_WIDTH_MM = 6.0
# Width of the frames the segmentation and registration models were trained
# on: 1024 A-scans over ~6 mm, so a 500 A-scan OCTA B-scan is resized to it.
MODEL_WIDTH = 1024
# Bulk axial registration of the B-scans, without lateral shift
VOLUME_REGISTRATION = replace(
    REGISTRATION,
    dy_bulk_only=True,
    correct_transversal=False,
    identify_failed_frames=False,
)


def octa_volumes(kinds: list[str]) -> pd.DataFrame:
    """The OCTA volumes of the database of these kinds, one row each.

    Columns ``volume`` (``patient/date/scan/eye``, relative to ``ROOT_DATA_MNT``), ``kind``,
    ``PatientId``, ``Date`` and ``Eye``.
    """
    names = {OCTA_KINDS[k]: k for k in kinds}
    with sqlite3.connect(f"file:{MEASUREMENTS_PATH}?mode=ro", uri=True) as con:
        df = pd.read_sql_query(
            "SELECT PatientId, Date, Eye, MeasureName, MeasureValue FROM measurements "
            f"WHERE MeasureName IN ({','.join('?' * len(names))})",
            con,
            params=list(names),
        )
    df = df.dropna(subset=["MeasureValue"])
    df["volume"] = (
        df["MeasureValue"].str.replace("\\", "/", regex=False).str.strip().str.strip("/")
    )
    df["kind"] = df["MeasureName"].map(names)
    df = df.drop_duplicates("volume").sort_values("volume")
    return df[["volume", "kind", "PatientId", "Date", "Eye"]].reset_index(drop=True)


def good_bscans(flow: np.ndarray) -> slice:
    """The B-scans left after dropping corrupted ones at both ends.

    Some acquisitions end with B-scans whose flow is uniform noise (mean ~128,
    against ~20 for tissue).
    """
    mean = flow.mean(axis=(1, 2))
    good = mean < 2 * np.median(mean)
    first = int(np.argmax(good))
    stop = len(good) - int(np.argmax(good[::-1]))
    return slice(first, stop)


def pad_bscans(a: np.ndarray, keep: slice, n: int, fill=0) -> np.ndarray:
    """``a`` over B-scans ``keep`` back on all ``n`` B-scans of the source."""
    out = np.full((n, *a.shape[1:]), fill, dtype=a.dtype)
    out[keep] = a
    return out


@torch.no_grad()
def shift_rows(vol: np.ndarray, dy: np.ndarray, device: str, batch: int = 16) -> np.ndarray:
    """``out[t, y] = vol[t, y + dy[t]]``, linear, 0 outside: the warp of ``segment_and_register``."""
    T, H, W = vol.shape
    out = np.empty_like(vol)
    for s in range(0, T, batch):
        e = min(s + batch, T)
        x = torch.from_numpy(vol[s:e]).to(device)[:, None].float()
        d = torch.from_numpy(dy[s:e]).to(device).float()[:, None].expand(-1, W)
        o, _ = warp(x, torch.zeros(e - s, device=device), d, (H, W))
        out[s:e] = o[:, 0].round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    return out


@torch.no_grad()
def register_volume(amp, flow, seg_model, reg_model, device, batch: int = 16):
    """Register the B-scans axially on the middle one.

    Returns the registered amplitude and flow, the registered choroid masks
    (all at the native width) and the bulk shift ``dy`` (T,) in rows.
    """
    T, H, W = amp.shape
    wide = torch.empty((T, H, MODEL_WIDTH), dtype=torch.uint8)
    for s in range(0, T, batch):
        x = torch.from_numpy(amp[s : s + batch]).to(device)[:, None].float()
        x = F.interpolate(x, size=(H, MODEL_WIDTH), mode="bilinear", align_corners=False)
        wide[s : s + batch] = x[:, 0].round().clamp(0, 255).to(torch.uint8).cpu()
    result = segment_and_register(
        wide, seg_model, reg_model, VOLUME_REGISTRATION,
        ref_idx=T // 2, device=device, verbose=False,
    )
    dy = result.transform["dy"].mean(axis=1).astype(np.float32)  # bulk: constant along x
    cols = ((np.arange(W) + 0.5) * MODEL_WIDTH / W).astype(np.intp)
    masks = result.registered_masks[:, :, cols]
    del result, wide
    return shift_rows(amp, dy, device), shift_rows(flow, dy, device), masks, dy


def load_volume(volume: Path) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude and flow read into memory as (B-scans, depth, A-scans) uint8."""
    amp, flow, _ = load_octa(volume)
    amp = np.ascontiguousarray(np.array(amp).transpose(0, 2, 1))
    flow = np.ascontiguousarray(np.array(flow).transpose(0, 2, 1))
    return amp, flow


def compute(amp, flow, scan_width_mm: float, seg_model, reg_model, device: str) -> dict:
    """Everything ``vesselness.npz`` holds, for one volume read by :func:`load_volume`."""
    n = len(amp)
    keep = good_bscans(flow)
    amp, flow = amp[keep], flow[keep]
    T, _, W = amp.shape

    amp, flow, masks, dy = register_volume(amp, flow, seg_model, reg_model, device)
    bm, csi = boundaries_from_masks(masks)
    del masks
    # Square scan: the width covers both the A-scans and the B-scans
    config = ChoroidVesselnessConfig(
        bscan_spacing_mm=scan_width_mm / T,
        ascan_spacing_mm=scan_width_mm / W,
        device=device,
    )
    vs = choroid_vessel_lumen(amp, flow, bm, csi, config)
    del amp, flow

    rows = vs.native_rows()

    def native(a):
        return pad_bscans(vs.to_native(a, rows), keep, n)

    return dict(
        response=native(vs.response.astype(np.float16)),
        vessels=native(vs.vessels),
        cores=native(vs.cores),
        centerline=pad_bscans(vs.centerline_to_native(rows), keep, n),
        direction=native(vs.direction.astype(np.float16)),
        choroid=native(vs.choroid),
        shadow=pad_bscans(vs.shadow, keep, n),
        bm=pad_bscans(vs.bm.astype(np.float32), keep, n, fill=np.nan),
        dy=pad_bscans(dy, keep, n, fill=np.nan),
        row0=rows[0],
        bscans=np.array([keep.start, keep.stop]),
        spacing_mm=np.array([config.bscan_spacing_mm, AXIAL_PIXEL_SIZE_MM, config.ascan_spacing_mm]),
        config=json.dumps(asdict(config)),
    )


def write(arrays: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out)  # a killed run never leaves a truncated file


def process(volume: Path, out: Path, scan_width_mm: float, seg_model, reg_model, device: str):
    """Load, compute and write one volume. Returns its vessel and centerline voxel counts."""
    amp, flow = load_volume(volume)
    arrays = compute(amp, flow, scan_width_mm, seg_model, reg_model, device)
    write(arrays, out)
    return arrays["vessels"].sum(), arrays["centerline"].sum()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"output root folder (default {DEFAULT_OUT})")
    p.add_argument("--kinds", nargs="+", choices=list(OCTA_KINDS), default=list(OCTA_KINDS),
                   help="which OCTA volumes")
    p.add_argument("--scan-width-mm", type=float, default=SCAN_WIDTH_MM,
                   help="width of the (square) scan")
    p.add_argument("--overwrite", action="store_true", help="recompute existing outputs")
    p.add_argument("--limit", type=int, default=None, help="process at most N volumes")
    p.add_argument("--num-shards", type=int, default=1,
                   help="split the volumes into N disjoint shards (one process per GPU)")
    p.add_argument("--shard", type=int, default=0, help="which shard this process handles, 0-based")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    tag = f" [{args.shard}/{args.num_shards}]" if args.num_shards > 1 else ""
    logger = setup_logging(
        "choroid_vesselness", args.out / "logs" / f"vesselness_shard{args.shard}.log", tag
    )

    df = octa_volumes(args.kinds)
    df = df.iloc[args.shard :: args.num_shards]
    todo, skipped, missing = [], 0, 0
    for volume, kind in zip(df["volume"], df["kind"]):
        out = args.out / volume / OUTPUT_NAME
        if out.exists() and not args.overwrite:
            skipped += 1
        elif not (ROOT_DATA_MNT / volume / "amplitude.bin").exists():
            missing += 1
        else:
            todo.append((volume, kind, out))
    logger.info(
        f"Kinds: {', '.join(args.kinds)} | Total: {len(df)} | Up to date: {skipped} "
        f"| Missing input: {missing} | To process: {len(todo)}"
    )
    if args.limit is not None:
        todo = todo[: args.limit]
        logger.info(f"--limit {args.limit}: processing the first {len(todo)}")
    if not todo:
        return

    seg_model = get_model(args.device)
    reg_model = get_registration_model().to(args.device)

    failed = []
    # One volume read ahead while the GPU works; writes are queued behind.
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        pending_writes: list[tuple[str, Future]] = []

        def check_writes(block: bool = False):
            for item in list(pending_writes):
                rel, fut = item
                if block or fut.done():
                    pending_writes.remove(item)
                    try:
                        fut.result()
                    except Exception as e:
                        failed.append(rel)
                        logger.error(f"FAILED write {rel}: {type(e).__name__}: {e}")

        next_load = reader.submit(load_volume, ROOT_DATA_MNT / todo[0][0])
        bar = tqdm(todo, desc="Volumes", unit="volume")
        for i, (volume, kind, out) in enumerate(bar):
            bar.set_description(volume)
            load = next_load
            if i + 1 < len(todo):
                next_load = reader.submit(load_volume, ROOT_DATA_MNT / todo[i + 1][0])
            try:
                t0 = time.perf_counter()
                amp, flow = load.result()
                t1 = time.perf_counter()
                arrays = compute(amp, flow, args.scan_width_mm, seg_model, reg_model, args.device)
                t2 = time.perf_counter()
                del amp, flow
                # Keep at most one volume's arrays waiting to be written
                check_writes(block=True)
                pending_writes.append((volume, writer.submit(write, arrays, out)))
                logger.info(
                    f"{volume} ({kind}): {arrays['vessels'].sum()} vessel voxels, "
                    f"{arrays['centerline'].sum()} centerline voxels "
                    f"| wait load {t1 - t0:.1f}s, compute {t2 - t1:.1f}s"
                )
                del arrays
            except Exception as e:  # one bad volume must not stop the run
                failed.append(volume)
                logger.error(f"FAILED {volume}: {type(e).__name__}: {e}")
            finally:
                # The GPU is shared: hand back what this volume reserved
                torch.cuda.empty_cache()
            bar.set_postfix(done=i + 1 - len(failed), failed=len(failed))
        check_writes(block=True)

    logger.info(f"Done: {len(todo) - len(failed)} | already there: {skipped} | failed: {len(failed)}")
    for rel in failed:
        logger.info(f"  failed: {rel}")


if __name__ == "__main__":
    main()
