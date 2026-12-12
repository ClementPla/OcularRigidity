"""Score the last checkpoint of every sweep run on the test split, one row per image.

Each run gets ``<run>/eval/test_last.parquet``; all runs together go to
``<sweep>/test_last.parquet``. Predictions go through ``segmentation.inference.infer``, as in
the cohort, without post-processing. ``--dida`` also writes ``<run>/eval/test_last.dida``.

    python -m ocularrigidity.scripts.segmentation.evaluate checkpoints/segmentation_sweep/<sweep id> [--dida]
"""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ocularrigidity.consts import AXIAL_PIXEL_SIZE_MM, CHOROID_SEGMENTATION_ROOT
from ocularrigidity.data import ChoroidSegmentationDataModule, Database
from ocularrigidity.data.datasets.annotated import AnnotatedChoroid
from ocularrigidity.segmentation.inference import infer
from ocularrigidity.segmentation.trainer.pl_module import ChoroidSegmentationModule

UM_PER_PX = AXIAL_PIXEL_SIZE_MM * 1e3
PLEX_PROTOCOLS = {"Rigidity": "plex_macula", "Deformation": "plex_onh"}


def image_source(device: str, stem: str) -> str:
    if device == "PLEX":
        protocol = stem.split("__")[2]
        if protocol not in PLEX_PROTOCOLS:
            raise ValueError(f"unknown PLEX protocol in {stem!r}")
        return PLEX_PROTOCOLS[protocol]
    return device.lower()


def image_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """``(H, W)`` bool masks; column errors over the columns the ground truth covers."""
    denom = pred.sum() + gt.sum()
    has_gt, has_pred = gt.any(0), pred.any(0)
    out = {
        "dice": 2 * (pred & gt).sum() / denom if denom else 1.0,
        "n_columns": int(has_gt.sum()),
        "thickness_mae_um": np.nan,
        "thickness_bias_um": np.nan,
        "upper_mae_um": np.nan,
        "csi_mae_um": np.nan,
        "missed_columns": np.nan,
    }
    if not has_gt.any():
        return out
    t_err = (pred.sum(0).astype(float) - gt.sum(0))[has_gt] * UM_PER_PX
    out["thickness_mae_um"] = np.abs(t_err).mean()
    out["thickness_bias_um"] = t_err.mean()
    out["missed_columns"] = float((has_gt & ~has_pred).sum() / has_gt.sum())
    both = has_gt & has_pred
    if both.any():
        top_err = pred.argmax(0) - gt.argmax(0)
        bottom_err = pred[::-1].argmax(0) - gt[::-1].argmax(0)
        out["upper_mae_um"] = np.abs(top_err)[both].mean() * UM_PER_PX
        out["csi_mae_um"] = np.abs(bottom_err)[both].mean() * UM_PER_PX
    return out


def test_images() -> list[tuple[dict, object, int]]:
    """``(info, dataset, index)`` of every test image; the datasets return resampled pairs."""
    dm = ChoroidSegmentationDataModule(databases=[Database.ANNOTATED, Database.OIMHS], num_workers=0)
    dm.setup()
    items = []
    for ds in dm.test.datasets:
        ds.transforms = None
        patients = ds.patient_ids
        for i in range(len(ds)):
            if isinstance(ds, AnnotatedChoroid):
                path, _, device = ds.files[i]
                info = {"device": device, "source": image_source(device, path.stem)}
            else:
                path = ds.files[i]
                info = {"device": "OIMHS", "source": "oimhs"}
            info |= {"patient": f"{info['device']}:{patients[i]}", "image": path.stem}
            items.append((info, ds, i))
    return items


@contextmanager
def dida_writer(path: Path, name: str):
    """Yields ``add(info, ds, i, pred)``: one frame per image, one sequence per source.

    Annotated images are referenced from ``CHOROID_SEGMENTATION_ROOT`` (the project's image
    folder); OIMHS files hold the B-scan and its label map side by side, so the B-scan is embedded.
    Masks are resampled to the native image size.
    """
    from didascalie import DidascalieProject, Label, ProjectConfig

    project = DidascalieProject.create(
        path,
        name=name,
        config=ProjectConfig(name=name, input_folder=str(CHOROID_SEGMENTATION_ROOT)),
        overwrite=True,
    )
    label_id = project.add_label(Label(name="choroid", color="#34C759"))
    sequences = {}

    def add(info, ds, i, pred):
        native, _ = ds.load_image(i)
        h, w = native.shape
        if pred.shape != (h, w):
            pred = cv2.resize(pred.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        source = info["source"]
        if source not in sequences:
            sequences[source] = project.add_sequence(source)
        if isinstance(ds, AnnotatedChoroid):
            relative = ds.files[i][0].relative_to(CHOROID_SEGMENTATION_ROOT).as_posix()
            frame = project.add_frame_reference(sequences[source], relative, w, h)
        else:
            relative = f"oimhs/{info['patient'].split(':', 1)[1]}_{info['image']}.png"
            frame = project.add_frame(sequences[source], native, relative_path=relative)
        project.add_annotation(frame, label_id, pred)

    try:
        with project.bulk():
            yield add
    finally:
        project.close()


def score_module(module, label: dict, images, device: str, dida: Path | None = None) -> pd.DataFrame:
    rows = []
    with dida_writer(dida, label["run"]) if dida else nullcontext() as add:
        for info, ds, i in tqdm(images, desc=label["run"], leave=False):
            image, gt = ds[i]
            pred = infer(module, image[None], batch_size=1, device=device, pin_memory=False)[0]
            rows.append(label | info | image_metrics(pred, gt > 0))
            if add:
                add(info, ds, i, pred)
    return pd.DataFrame(rows)


def evaluate_run(run: Path, images, device: str, dida: Path | None = None) -> pd.DataFrame:
    results = json.loads((run / "results.json").read_text())
    module = ChoroidSegmentationModule.load_from_checkpoint(
        str(run / "last.ckpt"), map_location=device, encoder_weights=None
    ).eval()
    label = {
        "model": results["args"].get("model") or f"{results['arch']}_{results['encoder']}",
        "seed": results["args"].get("seed"),
        "run": run.name,
    }
    df = score_module(module, label, images, device, dida)
    del module
    torch.cuda.empty_cache()
    return df


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n", 1)[1],
    )
    ap.add_argument("sweep", type=Path, help="folder holding the run folders")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dida", action="store_true", help="also write the predictions as a .dida")
    args = ap.parse_args()

    runs = sorted(p.parent for p in args.sweep.glob("*/results.json"))
    if not runs:
        raise SystemExit(f"no finished run (results.json) under {args.sweep}")
    images = test_images()
    frames = []
    for run in tqdm(runs, desc="runs"):
        out = run / "eval" / "test_last.parquet"
        dida = out.with_suffix(".dida") if args.dida else None
        if out.exists() and not (dida and not dida.exists()) and not args.overwrite:
            frames.append(pd.read_parquet(out))
            continue
        out.parent.mkdir(exist_ok=True)
        df = evaluate_run(run, images, f"cuda:{args.gpu}", dida)
        df.to_parquet(out)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(args.sweep / "test_last.parquet")
    table = (
        df.pivot_table(index="model", columns="source", values="thickness_mae_um", aggfunc="mean")
        .sort_values("plex_macula")
    )
    print("\nthickness MAE (um), mean over images:")
    print(table.round(2).to_string())
    print(f"\nwritten to {args.sweep / 'test_last.parquet'}")


if __name__ == "__main__":
    main()
