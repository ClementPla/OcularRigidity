"""Didascalie project to annotate the choroidal vessels on en face slabs at relative depth.

Only frames marked reviewed are training labels; ``<project>.slabs.npz`` maps frames back to the volume.

    python -m ocularrigidity.scripts.segmentation.vessel_slabs_didascalie --n 6
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, median_filter
from tqdm.auto import tqdm

from ocularrigidity.consts import AXIAL_PIXEL_SIZE_MM
from ocularrigidity.data.io import load_octa
from ocularrigidity.multiloc_videos.vessel_mapping import SCAN_MM, bm_outliers, bridge_bm
from ocularrigidity.segmentation.vessels.choroid3d import _fill_nan, flatten_on_boundary

ROOT = Path("/media/clement/Elements/OcularRigidity/MultiLoc")
CACHE = Path("/media/clement/HD/Santiago/MultilocationVideos/MultiLoc_10_30_2026")
REPO = Path(__file__).resolve().parents[4]
OUTPUT = REPO / "choroid_vessels_slabs.dida"

RELATIVE_EDGES = np.linspace(0.0, 1.0, 11)  # u from the BM (0) to the CSI (1)
BELOW_CSI_UM = (0.0, 35.0, 70.0, 105.0)  # slab edges under the CSI
DARK_WINDOW_UM = 250.0
MIN_ROWS = 2  # a slab never averages fewer native rows than this


def source_volume(angio_out: Path) -> Path:
    patient, date = angio_out.parts[-5], angio_out.parts[-4]
    return ROOT / patient / date / angio_out.name


def sequence_name(angio_out: Path) -> str:
    patient, date, eye = angio_out.parts[-5:-2]
    return f"{patient}_{date}_{eye}_{angio_out.name.split('_')[-2]}"


def boundaries(angio_out: Path):
    """BM in source rows, choroid thickness (rows), valid A-scans and the retinal shadow, (T, W)."""
    with np.load(angio_out / "vesselness.npz") as z:
        bm, dy, choroid, shadow = z["bm"], z["dy"], z["choroid"], z["shadow"]
    ok_t = np.isfinite(dy)
    has = choroid.any(axis=1)
    bm = _fill_nan(np.where(ok_t[:, None], bridge_bm(bm, ~has | bm_outliers(bm)), np.nan))
    thick = choroid.sum(axis=1).astype(np.float32)  # native rows (the band starts at the BM)
    thick = gaussian_filter(median_filter(thick, size=(3, 9)), sigma=(1, 3))
    valid = ok_t[:, None] & has & (thick > 10)
    return bm + np.nan_to_num(dy)[:, None], thick, valid, shadow


def slabs(amp: np.ndarray, bm_src: np.ndarray, thick: np.ndarray):
    """(n_slabs, T, W) mean amplitude of every slab, and each slab's row edges below the BM."""
    below = np.round(np.array(BELOW_CSI_UM) / (AXIAL_PIXEL_SIZE_MM * 1e3))
    depth = int(np.ceil(thick.max() + below[-1])) + 2
    flat = flatten_on_boundary(amp, bm_src, (0, depth)).astype(np.float32)  # (T, depth, W)
    cs = np.concatenate([np.zeros_like(flat[:, :1]), np.cumsum(flat, axis=1)], axis=1)
    del flat
    edges = [(RELATIVE_EDGES[i] * thick, RELATIVE_EDGES[i + 1] * thick) for i in range(len(RELATIVE_EDGES) - 1)]
    edges += [(thick + below[i], thick + below[i + 1]) for i in range(len(below) - 1)]
    out = []
    for r0, r1 in edges:
        a = np.clip(np.rint(r0), 0, depth - MIN_ROWS).astype(np.intp)
        b = np.clip(np.maximum(np.rint(r1), a + MIN_ROWS), 0, depth).astype(np.intp)
        top = np.take_along_axis(cs, a[:, None, :], axis=1)[:, 0]
        bot = np.take_along_axis(cs, b[:, None, :], axis=1)[:, 0]
        out.append((bot - top) / (b - a))
    return np.stack(out), edges


def to_uint8(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img[valid], (1, 99.7))
    return np.where(valid, np.clip((img - lo) / (hi - lo) * 255, 0, 255), 0).astype(np.uint8)


def dark(img: np.ndarray, valid: np.ndarray, spacing_um: float) -> np.ndarray:
    """Pixels of the lightly smoothed slab below their local mean (Niblack, k = 0)."""
    sm = gaussian_filter(img, 1.0)
    w = valid.astype(np.float32)
    s = DARK_WINDOW_UM / spacing_um
    mu = gaussian_filter(sm * w, s) / np.maximum(gaussian_filter(w, s), 1e-6)
    return (sm < mu) & valid






def is_onh(valid: np.ndarray) -> bool:
    T, W = valid.shape
    c = valid[T // 2 - T // 12 : T // 2 + T // 12, W // 2 - W // 12 : W // 2 + W // 12]
    return (~c).mean() > 0.15


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=6, help="number of Angio volumes (half macula, half ONH)")
    p.add_argument("--volumes", type=Path, nargs="*", help="Angio cache folders, instead of a random pick")
    p.add_argument("--no-prefill", dest="prefill", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUTPUT)
    args = p.parse_args()

    from didascalie import DidascalieProject, Label
    from didascalie.project import ProjectConfig

    rng = np.random.default_rng(args.seed)
    if args.volumes:
        volumes = list(args.volumes)
    else:
        found = sorted(f.parent for f in CACHE.glob("*/*/*/Angio/*/vesselness.npz"))
        rng.shuffle(found)
        eyes, volumes, onh = set(), [], {}
        for kind in (False, True) * args.n:  # alternate macula / ONH, one volume per eye
            for v in found:
                eye = v.parts[-5:-2]
                if v in volumes or eye in eyes:
                    continue
                if v not in onh:  # the stored choroid mask is thin but not empty over the disc
                    onh[v] = is_onh(boundaries(v)[2])
                if onh[v] == kind:
                    volumes.append(v)
                    eyes.add(eye)
                    break
            if len(volumes) == args.n:
                break

    if args.out.exists():
        raise SystemExit(f"{args.out} exists: give another --out, or remove it")
    project = DidascalieProject.create(
        args.out,
        name="Choroid vessels (relative-depth slabs)",
        config=ProjectConfig(images_embedded=True, embed_threshold_kb=None),
    )
    geometry = {}
    with project as pj:
        for name, color in (("vessel", "#FF3B30"), ("uncertain", "#FFCC00"),
                            ("retinal shadow", "#007AFF")):
            pj.add_label(Label(name=name, color=color))
        for v in tqdm(volumes, desc="volumes"):
            bm_src, thick, valid, shadow = boundaries(v)
            amp, _, _ = load_octa(source_volume(v))
            amp = np.ascontiguousarray(np.asarray(amp).transpose(0, 2, 1))  # (B-scans, depth, A-scans)
            stack, edges = slabs(amp, bm_src, thick)
            del amp
            spacing_um = SCAN_MM / valid.shape[1] * 1e3
            shadow_edge = shadow & ~binary_erosion(shadow, iterations=2)  # outlines, so the vessels under stay visible

            def frames():
                for k, img in enumerate(stack):
                    masks = {"retinal shadow": shadow_edge}
                    if args.prefill:
                        masks["vessel"] = dark(img, valid, spacing_um)
                    yield to_uint8(img, valid), masks

            name = sequence_name(v)
            pj.import_sequence(name, frames())
            geometry[f"{name}/bm_src"] = bm_src.astype(np.float32)
            geometry[f"{name}/thick"] = thick.astype(np.float32)
            geometry[f"{name}/valid"] = valid
            geometry[f"{name}/volume"] = str(source_volume(v))
            mean_um = thick[valid].mean() * AXIAL_PIXEL_SIZE_MM * 1e3
            tqdm.write(f"{name}: {len(stack)} slabs, choroid {mean_um:.0f} um, "
                       f"{'ONH' if is_onh(valid) else 'macula'}")

    np.savez_compressed(
        args.out.with_suffix(".slabs.npz"),
        relative_edges=RELATIVE_EDGES,
        below_csi_um=np.array(BELOW_CSI_UM),
        sequences=json.dumps([sequence_name(v) for v in volumes]),
        **geometry,
    )
    print(f"Wrote {args.out} ({len(volumes)} volumes)")


if __name__ == "__main__":
    main()
