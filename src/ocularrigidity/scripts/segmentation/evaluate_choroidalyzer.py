import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ocularrigidity.data.datasets.generic import PLEX_PIXEL_SIZE_MM
from ocularrigidity.scripts.segmentation.evaluate import dida_writer, image_metrics, test_images

DEFAULT_REPO = Path("/home/clement/Documents/Projets/Choroidalyzer")
DEFAULT_OUT = Path("checkpoints/segmentation_eval/choroidalyzer_test.parquet")
# (axial, lateral) mm per pixel; Choroidalyzer's DEFAULT_SCALE is (lateral, axial) in um
CHOROIDALYZER_PIXEL_SIZE_MM = (3.87e-3, 11.49e-3)
DIVISOR = 128  # 2 ** depth of its U-Net, which does not pad


def region_probability(choroidalyzer, image: np.ndarray) -> np.ndarray:
    """Region probability of a PLEX-grid ``uint8`` B-scan, on the PLEX grid."""
    h, w = image.shape
    fy = PLEX_PIXEL_SIZE_MM[0] / CHOROIDALYZER_PIXEL_SIZE_MM[0]
    fx = PLEX_PIXEL_SIZE_MM[1] / CHOROIDALYZER_PIXEL_SIZE_MM[1]
    small = cv2.resize(image, (round(w * fx), round(h * fy)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    padded = np.pad(small, ((0, -sh % DIVISOR), (0, -sw % DIVISOR)), mode="reflect")
    region = choroidalyzer.predict(padded)[0, :sh, :sw].numpy()
    return cv2.resize(region, (w, h), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser(description="Score Choroidalyzer on the test split, one row per image.")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Choroidalyzer clone")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--dida", action="store_true", help="also write the predictions next to --out")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    from choroidalyze import Choroidalyzer

    choroidalyzer = Choroidalyzer(device=f"cuda:{args.gpu}")
    threshold = choroidalyzer.default_thresholds[0]
    label = {"model": "choroidalyzer", "seed": None, "run": "choroidalyzer"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dida = args.out.with_suffix(".dida") if args.dida else None
    rows = []
    with dida_writer(dida, "choroidalyzer") if dida else nullcontext() as add:
        for info, ds, i in tqdm(test_images(), desc="choroidalyzer"):
            image, gt = ds[i]
            pred = region_probability(choroidalyzer, image) >= threshold
            rows.append(label | info | image_metrics(pred, gt > 0))
            if add:
                add(info, ds, i, pred)

    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    print("\nthickness MAE (um), mean over images:")
    print(df.groupby("source").thickness_mae_um.mean().round(2).to_string())
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
