"""Rank layer4 channels on clean calibration images and evaluate masks."""

import torch
from torch.utils.data import DataLoader

from .data import CalibrationImages, Images, calibration_samples, split_samples
from .evaluate import evaluate, load_model, paired_loader, write_rows


@torch.inference_mode()
def rank_channels(model, calibration, device, ranking):
    totals = None

    def collect(_module, _inputs, features):
        nonlocal totals
        responses = features.abs() if ranking == "absolute" else features
        sums = responses.mean(dim=(2, 3)).sum(dim=0)
        totals = sums if totals is None else totals + sums

    handle = model.layer4.register_forward_hook(collect)
    try:
        for images, _ in calibration:
            model(images.to(device))
    finally:
        handle.remove()
    return totals.argsort()


def prune(args):
    training, validation = split_samples(args.data)
    calibration = DataLoader(CalibrationImages(calibration_samples(training)), batch_size=64,
                             num_workers=args.workers)
    loader = paired_loader(Images(validation), "edge", workers=args.workers)
    model = load_model(args.checkpoint, args.device, args.legacy)
    order = rank_channels(model, calibration, args.device, args.ranking)
    rows = []
    for count in args.counts:
        keep = torch.ones(len(order), device=args.device)
        keep[order[:count]] = 0

        def mask(_module, _inputs, features):
            return features * keep.view(1, -1, 1, 1)

        handle = model.layer4.register_forward_hook(mask)
        try:
            metrics = evaluate(model, loader, args.device)
        finally:
            handle.remove()
        rows.append(dict(pruned=count, ranking=args.ranking, **metrics))
    write_rows(args.output, rows)
