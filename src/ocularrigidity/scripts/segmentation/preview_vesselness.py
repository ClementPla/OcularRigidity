"""Preview in napari a ``vesselness.npz`` written by ``choroid_vesselness``.

    python -m ocularrigidity.scripts.segmentation.preview_vesselness <vesselness.npz> --source <OCTA folder>
"""

import argparse
from pathlib import Path

import napari
import numpy as np

from ocularrigidity.data.io import load_octa


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("file", type=Path, help="vesselness.npz")
    p.add_argument("--source", type=Path, help="volume folder, to show its amplitude")
    p.add_argument("--depth-scale", type=float, default=1.0,
                   help="stretch the depth axis by this factor")
    args = p.parse_args()

    d = np.load(args.file)
    t0, t1 = (int(x) for x in d["bscans"])  # B-scans outside were dropped
    row0, rows = int(d["row0"]), d["response"].shape[1]
    scale = np.array(d["spacing_mm"]) * [1, args.depth_scale, 1]
    translate = np.array([t0, row0, 0]) * scale  # native position of index 0
    layer = dict(scale=scale, translate=translate)

    v = napari.Viewer(ndisplay=3, title=str(args.file.parent))

    if args.source is not None:
        amp = np.array(load_octa(args.source)[0][t0:t1])  # (B-scans, A-scans, depth)
        # Registered row y of B-scan t is native row y + dy[t], linearly interpolated
        y = np.arange(row0, row0 + rows)[None, :] + d["dy"][t0:t1, None]
        y0 = np.floor(y).astype(np.intp)
        f = (y - y0)[:, None, :]

        def rows_at(r):
            return np.take_along_axis(amp, np.clip(r, 0, amp.shape[2] - 1)[:, None, :], 2)

        amp = ((1 - f) * rows_at(y0) + f * rows_at(y0 + 1)).astype(np.uint8).transpose(0, 2, 1)
        v.add_image(amp, name="amplitude", colormap="gray", opacity=0.5,
                    contrast_limits=tuple(np.percentile(amp, [1, 99.8])), **layer)

    response = d["response"][t0:t1].astype(np.float32)
    choroid = d["choroid"][t0:t1]
    v.add_image(response, name="response", colormap="inferno", rendering="mip",
                blending="additive", visible=False,
                contrast_limits=tuple(np.percentile(response[choroid], [50, 99.5])),
                **layer)

    v.add_labels(d["vessels"][t0:t1].astype(np.uint8), name="vessels", opacity=0.4,
                 **layer)

    centerline = d["centerline"][t0:t1]
    pts = np.argwhere(centerline)
    axis = np.abs(d["direction"][t0:t1][centerline].astype(np.float32))
    rgb = axis[:, [2, 0, 1]] / np.maximum(axis.max(1, keepdims=True), 1e-6)
    v.add_points(pts, name="centerline (direction)", size=2, border_width=0,
                 face_color=np.c_[rgb, np.ones(len(rgb))], **layer)

    print(f"{d['vessels'].sum()} vessel voxels, {len(pts)} centerline voxels")
    napari.run()


if __name__ == "__main__":
    main()
