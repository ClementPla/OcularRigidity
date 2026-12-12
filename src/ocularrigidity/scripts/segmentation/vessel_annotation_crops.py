"""Crops of Angio volumes to annotate the choroidal vessels in 3D (opened by ``annotate_vessels_napari``).

    python -m ocularrigidity.scripts.segmentation.vessel_annotation_crops "<Angio cache folder>" --random 3
"""

import argparse
from pathlib import Path

import numpy as np

from ocularrigidity.consts import AXIAL_PIXEL_SIZE_MM
from ocularrigidity.data.io import load_octa
from ocularrigidity.multiloc_videos.vessel_mapping import SCAN_MM, bm_outliers, bridge_bm
from ocularrigidity.segmentation.vessels.choroid3d import _fill_nan, flatten_on_boundary, vessel_mask

ROOT = Path("/media/clement/Elements/OcularRigidity/MultiLoc")
OUT = Path("/media/clement/HD/Santiago/OcularRigidity/vessel_annotation/crops")
DEPTH_BIN = 6  # native rows per slice: 11.7 um, about the 12 um lateral spacing
ABOVE_BM = 30  # native rows kept above the BM, so the RPE is in view
BELOW_CHOROID = 60  # native rows kept below the deepest choroid of the crop
PAD = 60  # lateral context (px) for the local z-score of the loose prefill
LOOSE = dict(low=0.5, high=1.5, window_um=(1000.0, 300.0, 1000.0))


def source_volume(angio_out: Path, root: Path = ROOT) -> Path:
    """Raw Angio folder of a cache folder ``<output>/<patient>/<date>/<eye>/Angio/<name>``."""
    patient, date = angio_out.parts[-5], angio_out.parts[-4]
    return root / patient / date / angio_out.name


def crop_name(angio_out: Path, cy: float, cx: float) -> str:
    patient, date, eye = angio_out.parts[-5:-2]
    clock = angio_out.name.split("_")[-2]  # acquisition time, tells the two volumes of an eye apart
    return f"{patient}_{date}_{eye}_{clock}_y{cy:+.2f}_x{cx:+.2f}"


def bin_depth(a: np.ndarray, b: int = DEPTH_BIN) -> np.ndarray:
    """(T, Z, W) -> (Z // b, T, W), mean over each bin of b rows."""
    T, Z, W = a.shape
    Z = Z // b * b
    return a[:, :Z].reshape(T, Z // b, b, W).mean(axis=2, dtype=np.float32).transpose(1, 0, 2)


def make_crop(angio_out: Path, cy: float, cx: float, size_mm: float, z, src, out_dir: Path) -> Path:
    """One crop centred at (cx, cy) mm (x along the A-scans, y along the B-scans, 0 = centre)."""
    amp, bm_src, bm_reg, row0 = src
    T, W = bm_reg.shape
    n_t, n_w = round(size_mm / SCAN_MM * T), round(size_mm / SCAN_MM * W)
    t0 = int(round((cy / SCAN_MM + 0.5) * T - n_t / 2))
    w0 = int(round((cx / SCAN_MM + 0.5) * W - n_w / 2))
    t0, w0 = np.clip(t0, 0, T - n_t), np.clip(w0, 0, W - n_w)
    # padded window for the loose prefill's local statistics
    pt0, pt1 = max(t0 - PAD, 0), min(t0 + n_t + PAD, T)
    pw0, pw1 = max(w0 - PAD, 0), min(w0 + n_w + PAD, W)

    choroid_p = flatten_on_boundary(z["choroid"][pt0:pt1, :, pw0:pw1], bm_reg[pt0:pt1, pw0:pw1] - row0, (0, 400))
    inner = (slice(t0 - pt0, t0 - pt0 + n_t), slice(None), slice(w0 - pw0, w0 - pw0 + n_w))
    thick = choroid_p[inner].sum(axis=1)
    depth = int(np.ceil((np.percentile(thick, 99) + BELOW_CHOROID + ABOVE_BM) / DEPTH_BIN) * DEPTH_BIN)
    rows = (-ABOVE_BM, depth - ABOVE_BM)  # native rows relative to the BM

    def flat_reg(a, pad=False):  # stored (registered) arrays, flattened on the BM
        ts, ws = (slice(pt0, pt1), slice(pw0, pw1)) if pad else (slice(t0, t0 + n_t), slice(w0, w0 + n_w))
        return flatten_on_boundary(a[ts, :, ws], bm_reg[ts, ws] - row0, rows)

    image = flatten_on_boundary(
        np.ascontiguousarray(amp[t0 : t0 + n_t, w0 : w0 + n_w].transpose(0, 2, 1)),
        bm_src[t0 : t0 + n_t, w0 : w0 + n_w],
        rows,
    )
    choroid = flat_reg(z["choroid"])
    saved = flat_reg(z["vessels"])
    response_p = flat_reg(z["response"], pad=True).astype(np.float32)
    loose = vessel_mask(response_p, flat_reg(z["choroid"], pad=True), tuple(z["spacing_mm"]), **LOOSE)[inner]

    spacing = (AXIAL_PIXEL_SIZE_MM * DEPTH_BIN, SCAN_MM / T, SCAN_MM / W)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{crop_name(angio_out, cy, cx)}.npz"
    np.savez_compressed(
        path,
        image=bin_depth(image).astype(np.float32),
        choroid=bin_depth(choroid) > 0.5,
        prefill_saved=bin_depth(saved) > 0.5,
        prefill_loose=bin_depth(loose) > 0.5,
        spacing_mm=np.array(spacing),
        # to map back: slice s covers native rows BM + rows[0] + s*DEPTH_BIN ... + DEPTH_BIN of
        # B-scans t0.. and A-scans w0.. (BM: ``bm`` of vesselness.npz + dy, source rows)
        t0=t0,
        w0=w0,
        rows=np.array(rows),
        depth_bin=DEPTH_BIN,
        angio_out=str(angio_out),
        volume=str(source_volume(angio_out)),
    )
    print(
        f"{path.name}: {n_t}x{n_w} A-scans ({size_mm} mm), {depth // DEPTH_BIN} slices "
        f"({depth * AXIAL_PIXEL_SIZE_MM * 1e3:.0f} um); vessel fraction of the choroid "
        f"saved {saved[choroid].mean():.0%}, loose {loose[choroid].mean():.0%}"
    )
    return path


def random_centres(choroid_any: np.ndarray, ok_t: np.ndarray, n: int, size_mm: float, seed: int):
    """Up to n non-overlapping crop centres (mm) whose every A-scan has a choroid."""
    T, W = choroid_any.shape
    n_t, n_w = round(size_mm / SCAN_MM * T), round(size_mm / SCAN_MM * W)
    good = choroid_any & ok_t[:, None]
    rng = np.random.default_rng(seed)
    centres = []
    for _ in range(2000):
        t0, w0 = rng.integers(0, T - n_t), rng.integers(0, W - n_w)
        if not good[t0 : t0 + n_t, w0 : w0 + n_w].all():
            continue
        cy = ((t0 + n_t / 2) / T - 0.5) * SCAN_MM
        cx = ((w0 + n_w / 2) / W - 0.5) * SCAN_MM
        if all(max(abs(cy - y), abs(cx - x)) >= size_mm for y, x in centres):
            centres.append((cy, cx))
        if len(centres) == n:
            break
    return centres


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("angio_out", type=Path, help="cache folder of the Angio volume (holds vesselness.npz)")
    p.add_argument("--centre", type=float, nargs=2, action="append", metavar=("Y_MM", "X_MM"),
                   help="crop centre in mm from the volume centre (repeatable)")
    p.add_argument("--random", type=int, default=0, help="number of random crops with choroid throughout")
    p.add_argument("--size-mm", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path, default=ROOT, help="raw MultiLoc root")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    with np.load(args.angio_out / "vesselness.npz") as f:  # npz members decompress on every access
        z = {k: f[k] for k in ("response", "vessels", "choroid", "bm", "dy", "row0", "spacing_mm")}
    dy, row0 = z["dy"], int(z["row0"])
    ok_t = np.isfinite(dy)
    choroid_any = z["choroid"].any(axis=1)
    bm = bridge_bm(z["bm"], ~choroid_any | bm_outliers(z["bm"]))
    bm_reg = _fill_nan(np.where(ok_t[:, None], bm, np.nan))
    bm_src = bm_reg + np.nan_to_num(dy)[:, None]  # registered row y is source row y + dy[t]
    amp, _, _ = load_octa(source_volume(args.angio_out, args.root))  # (B-scans, A-scans, depth) memmap

    centres = [tuple(c) for c in args.centre or []]
    centres += random_centres(choroid_any, ok_t, args.random, args.size_mm, args.seed)
    if not centres:
        p.error("give --centre and/or --random")
    for cy, cx in centres:
        make_crop(args.angio_out, cy, cx, args.size_mm, z, (amp, bm_src, bm_reg, row0), args.out)


if __name__ == "__main__":
    main()
