"""Command-line entry points for the GTSRB report."""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, default=Path("data"))
    shared.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device index such as cuda:0")
    shared.add_argument("--workers", type=int, default=2)
    shared.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)

    training = sub.add_parser("train", parents=[shared], help="Train a model from the report")
    training.add_argument("--kind", choices=("clean", "white", "edge", "adaptive"), required=True)
    training.add_argument("--seed", choices=(0, 1, 2), type=int, required=True)
    training.add_argument("--epochs", type=int, default=50)

    checkpoint = argparse.ArgumentParser(add_help=False)
    checkpoint.add_argument("--checkpoint", type=Path, required=True)
    checkpoint.add_argument("--legacy", action="store_true", help="Allow trusted BackdoorBench pickle checkpoints")

    scoring = sub.add_parser("evaluate", parents=[shared, checkpoint], help="Evaluate baseline and JPEG conditions")
    scoring.add_argument("--trigger", choices=("white", "edge"), required=True)
    scoring.add_argument("--split", choices=("validation", "test"), default="validation")
    scoring.add_argument("--qualities", type=int, nargs="+", choices=(0, 95, 75, 50), default=[0, 95, 75, 50])

    cam = sub.add_parser("gradcam", parents=[shared, checkpoint], help="Render the report's Grad-CAM comparison")
    cam.add_argument("--adaptive-checkpoint", type=Path, required=True)
    cam.add_argument("--index", type=int, default=411)

    pruning = sub.add_parser("prune", parents=[shared, checkpoint], help="Evaluate layer4 channel masks")
    pruning.add_argument("--ranking", choices=("signed", "absolute"), default="signed")
    pruning.add_argument("--counts", nargs="+", type=int, choices=range(513), metavar="K", default=[0, 114])

    repair = sub.add_parser("nad", parents=[shared, checkpoint], help="Evaluate NAD on the official test set")
    source = repair.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path, help="Clean Seed 0 teacher state dict")
    source.add_argument("--repaired-checkpoint", type=Path, help="Evaluate an existing NAD state dict")
    args = parser.parse_args()
    if args.workers < 0 or (args.command == "train" and args.epochs < 1):
        parser.error("workers must be nonnegative and epochs must be positive")
    return args


def main():
    args = parse_args()
    import torch

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.command == "train":
        from .train import train
        train(args)
    elif args.command == "evaluate":
        from .data import Images, official_test, split_samples
        from .evaluate import evaluate, load_model, paired_loader, write_rows

        images = official_test(args.data) if args.split == "test" else Images(split_samples(args.data)[1])
        model = load_model(args.checkpoint, args.device, args.legacy)
        rows = []
        for quality in args.qualities:
            loader = paired_loader(images, args.trigger, quality, args.workers)
            rows.append(dict(split=args.split, trigger=args.trigger, quality=quality,
                             **evaluate(model, loader, args.device)))
        write_rows(args.output, rows)
    elif args.command == "gradcam":
        from .gradcam import gradcam
        gradcam(args)
    elif args.command == "prune":
        from .prune import prune
        prune(args)
    elif args.command == "nad":
        from .nad import nad
        nad(args)


if __name__ == "__main__":
    main()
