"""Command-line entry points. One graph is built per field."""

import argparse
from pathlib import Path

from .images import detect, fields, model_coords, patches, read_centres, slide


def positive(s):
    value = int(s)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected positive integer")
    return value


def parser():
    ap = argparse.ArgumentParser(prog="hecelltype")
    commands = ap.add_subparsers(dest="action", required=True)
    for action in ["detect", "patches", "embed", "predict", "run", "train"]:
        p = commands.add_parser(action)
        p.add_argument("--out", type=Path, required=True, help="New output directory")
        if action not in ("train", "predict"):
            p.add_argument("--image", type=Path, required=True)
            p.add_argument("--rois", type=Path, help="Optional array_id and bbox CSV")
            p.add_argument("--tiles", type=positive, default=8)
            p.add_argument("--stardist-dir", type=Path)
            if action != "detect":
                p.add_argument(
                    "--centres",
                    type=Path,
                    help="Level-zero x,y CSV. Omit for StarDist.",
                )
                p.add_argument("--batch", type=positive, default=64)
        if action in ("run", "embed"):
            p.add_argument("--uni2", type=Path, required=True)
            p.add_argument("--fp32", action="store_true")
            p.add_argument("--save-patches", action="store_true")
        if action in ("run", "predict"):
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--block", type=positive, default=512)
        if action == "predict":
            p.add_argument("--features", type=Path, required=True, nargs="+")
            p.add_argument("--slide-width", type=positive)
        if action not in ("detect", "patches"):
            p.add_argument(
                "--device", help="Defaults to CUDA if available, otherwise CPU"
            )
        if action == "train":
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--epochs", type=positive, default=100)
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--lr", type=float, default=0.0005)
    return ap


def prepare(args):
    with slide(args.image) as img:
        rois = fields(img.shape, args.rois)
        if getattr(args, "centres", None):
            table = read_centres(args.centres, rois)
        else:
            table = detect(img, rois, args.tiles, args.stardist_dir)
        table.to_csv(args.out / "centres.csv", index=False)
        if args.action == "detect":
            return []
        if args.action == "run" and (table.groupby("array_id").size() < 9).any():
            raise ValueError("At least nine nuclei per ROI are needed for 8-NN")
        from .encoder import extract, uni2

        net = None if args.action == "patches" else uni2(args.uni2, args.device)
        paths = []
        for roi in rois.itertuples():
            group = table.loc[table.array_id == roi.array_id]
            xy = group[["x", "y"]].to_numpy()
            stream = patches(img, roi, xy, args.batch)
            target = args.out / (roi.array_id + ".h5")
            temp = target.with_suffix(".partial.h5")
            extract(
                temp,
                group,
                model_coords(xy, img.shape[1]),
                stream,
                net,
                getattr(args, "device", "cpu"),
                amp=not getattr(args, "fp32", False),
                save_patches=net is None or args.save_patches,
            )
            temp.replace(target)
            paths.append(target)
            print(f"{target}: {len(group)} centres", flush=True)
        return paths


def main(argv=None):
    args = parser().parse_args(argv)
    if hasattr(args, "device") and not args.device:
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.out.exists():
        raise SystemExit("Output already exists. Select a new directory.")
    args.out.mkdir(parents=True)
    if args.action == "train":
        from .train import train

        return train(args)
    paths = args.features if args.action == "predict" else prepare(args)
    if args.action not in ("run", "predict"):
        return
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Use unique feature filenames")
    from .predict import load_ensemble, predict, read_features, write_predictions

    models = load_ensemble(args.model, args.device)
    for path in paths:
        frame, features, coords = read_features(
            path, getattr(args, "slide_width", None)
        )
        result = predict(features, coords, models, args.device, args.block)
        dest = args.out / (path.stem + ".predictions.csv")
        write_predictions(frame, *result, dest)
        print(f"{dest}: {len(frame)} predictions", flush=True)
