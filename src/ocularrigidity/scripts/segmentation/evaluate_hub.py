import argparse
from pathlib import Path

from ocularrigidity.consts import SEGMENTATION_REVISION
from ocularrigidity.scripts.segmentation.evaluate import score_module, test_images
from ocularrigidity.segmentation.utils import get_choroid_segmentation_model


def main():
    ap = argparse.ArgumentParser(
        description="Score the Hub segmentation model on the test split, one row per image."
    )
    ap.add_argument("--revision", default=SEGMENTATION_REVISION, help="Hub revision")
    ap.add_argument("--out", type=Path, default=None, help="default: checkpoints/segmentation_eval/hub_<revision>_test.parquet")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--dida", action="store_true", help="also write the predictions next to --out")
    args = ap.parse_args()

    out = args.out or Path(f"checkpoints/segmentation_eval/hub_{args.revision}_test.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu}"
    module = get_choroid_segmentation_model(args.revision).to(device)
    hp = module.hparams
    label = {
        "model": f"hub_{args.revision}",
        "seed": None,
        "run": f"hub_{args.revision}",
    }
    dida = out.with_suffix(".dida") if args.dida else None
    df = score_module(module, label, test_images(), device, dida)

    df.to_parquet(out)
    print(f"\n{label['model']} ({hp.get('arch')} / {hp.get('encoder_name')}): thickness MAE (um), mean over images:")
    print(df.groupby("source").thickness_mae_um.mean().round(2).to_string())
    print(f"\nwritten to {out}" + (f" and {dida}" if dida else ""))


if __name__ == "__main__":
    main()
