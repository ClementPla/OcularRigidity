"""Annotate the choroidal vessels of one crop (``vessel_annotation_crops``) in napari with nnInteractive.

Runs in the ``nninteractive`` conda env; Shift-S saves the labels.

    conda run -n nninteractive python src/ocularrigidity/scripts/segmentation/annotate_vessels_napari.py <crop.npz or folder>
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import napari
import numpy as np
from magicgui.widgets import Container, Label, PushButton
from scipy.ndimage import gaussian_filter

NNI_PREFIXES = ("nnInteractive - Label Layer", "semantic map", "instance map", "object ")
SMOOTH_VOXELS = 1.0  # ~12 um
DARK_WINDOW_UM = 250.0
VOXEL_UM = 12.0


def dark_prefill(image: np.ndarray, choroid: np.ndarray, k: float = 0.0) -> np.ndarray:
    """Choroid voxels of the smoothed image below their local mean - k * local SD (Niblack)."""
    sm = gaussian_filter(image, SMOOTH_VOXELS)
    s = DARK_WINDOW_UM / VOXEL_UM
    sigma = (s / 2, s, s)  # shorter in depth: the attenuation changes faster along it
    w = choroid.astype(np.float32)
    den = np.maximum(gaussian_filter(w, sigma), 1e-6)
    mu = gaussian_filter(sm * w, sigma) / den
    sd = np.sqrt(np.maximum(gaussian_filter(sm * sm * w, sigma) / den - mu**2, 0))
    return (sm < mu - k * sd) & choroid


def pick_crop(path: Path, labels_dir: Path) -> Path:
    if path.is_file():
        return path
    todo = [p for p in sorted(path.glob("*.npz")) if not (labels_dir / p.name).exists()]
    if not todo:
        raise SystemExit(f"every crop in {path} has labels in {labels_dir}")
    return todo[0]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("crop", type=Path, help="crop .npz, or a folder of crops")
    p.add_argument("--labels-dir", type=Path, help="default: 'labels' next to the crops folder")
    args = p.parse_args()

    crops_dir = args.crop if args.crop.is_dir() else args.crop.parent
    labels_dir = args.labels_dir or crops_dir.parent / "labels"
    crop = pick_crop(args.crop, labels_dir)
    out = labels_dir / crop.name
    c = np.load(crop)
    image, spacing = c["image"], tuple(c["spacing_mm"])

    previous_s = 0.0
    if out.exists():
        with np.load(out) as f:
            vessels = f["vessels"].astype(np.uint8)
            previous_s = float(f["seconds"])
    else:
        vessels = np.zeros(image.shape, np.uint8)

    v = napari.Viewer(title=f"{crop.stem}  ({image.shape[0]} slices, {spacing[1] * 1e3:.0f} um voxels)")
    lim = np.percentile(image, (1, 99.7))
    v.add_image(image, name="amplitude", scale=spacing, contrast_limits=lim, colormap="gray", visible=False)
    smoothed = gaussian_filter(image, SMOOTH_VOXELS)
    v.add_image(smoothed, name="smoothed", scale=spacing, colormap="gray",
                contrast_limits=np.percentile(smoothed, (1, 99.7)))
    ch = v.add_labels(c["choroid"].astype(np.uint8), name="choroid", scale=spacing, opacity=0.5)
    ch.contour = 1
    v.add_labels(c["prefill_saved"].astype(np.uint8), name="prefill saved", scale=spacing, visible=False)
    v.add_labels(c["prefill_loose"].astype(np.uint8) * 3, name="prefill loose", scale=spacing, visible=False)
    v.add_labels(dark_prefill(image, c["choroid"]).astype(np.uint8) * 4, name="prefill dark", scale=spacing,
                 visible=False)
    lab = v.add_labels(vessels, name="vessels", scale=spacing, opacity=0.45)
    v.dims.axis_labels = ("depth", "y (B-scans)", "x (A-scans)")
    v.dims.set_point(0, spacing[0] * image.shape[0] // 2)
    v.layers.selection.active = v.layers["smoothed"]  # nnInteractive initialises on the selected image

    v.window.add_plugin_dock_widget("napari-nninteractive", "nnInteractive")

    opened = time.monotonic()
    status = Label(value=f"{out.name}\n{'labels loaded' if out.exists() else 'new'}; "
                         f"{previous_s / 60:.0f} min so far")

    def add_nninteractive():
        layers = [l for l in v.layers if l.name.startswith(NNI_PREFIXES) and l is not lab]
        n = 0
        for l in layers:
            m = np.asarray(l.data) > 0
            n += int(m.sum())
            lab.data[m] = 1
        lab.refresh()
        status.value = f"added {n} voxels from {len(layers)} nnInteractive layer(s)"

    def from_prefill(name):
        lab.data[np.asarray(v.layers[name].data) > 0] = 1
        lab.refresh()
        status.value = f"vessels |= {name}"

    def save(*_):
        seconds = previous_s + time.monotonic() - opened
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(tmp, vessels=lab.data > 0, seconds=seconds, saved=datetime.now().isoformat(),
                            crop=str(crop))
        tmp.replace(out)
        frac = (lab.data > 0)[c["choroid"]].mean()
        status.value = f"saved {out.name}\n{seconds / 60:.1f} min, vessel fraction of the choroid {frac:.0%}"

    buttons = [
        ("Add nnInteractive result to vessels", add_nninteractive),
        ("Start from dark prefill", lambda: from_prefill("prefill dark")),
        ("Start from loose prefill", lambda: from_prefill("prefill loose")),
        ("Start from saved prefill", lambda: from_prefill("prefill saved")),
        ("Save (Shift-S)", save),
    ]
    widgets = []
    for text, fn in buttons:
        b = PushButton(text=text)
        b.changed.connect(fn)
        widgets.append(b)
    v.window.add_dock_widget(Container(widgets=[*widgets, status]), name="Vessel annotation", area="left")
    v.bind_key("Shift-S", save, overwrite=True)
    napari.run()


if __name__ == "__main__":
    main()
