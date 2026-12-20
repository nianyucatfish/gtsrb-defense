"""Neural Attention Distillation on the report's 500 clean images."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CalibrationImages, calibration_samples, official_test, split_samples
from .evaluate import evaluate, load_model, paired_loader, write_rows


@contextmanager
def capture_layers(model):
    outputs = []
    hooks = [
        getattr(model, name).register_forward_hook(lambda _m, _i, output: outputs.append(output))
        for name in ("layer2", "layer3", "layer4")
    ]
    try:
        yield outputs
    finally:
        for hook in hooks:
            hook.remove()


def attention(features):
    return F.normalize(features.square().sum(1).flatten(1), dim=1)


def repair(student, teacher, images, labels):
    with capture_layers(teacher) as teacher_layers, torch.no_grad():
        reference = [[], [], []]
        for batch in images.split(64):
            teacher_layers.clear()
            teacher(batch)
            for maps, features in zip(reference, teacher_layers):
                maps.append(attention(features))
        reference = [torch.cat(maps) for maps in reference]

    optimizer = torch.optim.SGD(student.parameters(), lr=0.001, momentum=0.9)
    generator = torch.Generator().manual_seed(42)
    student.train()
    with capture_layers(student) as student_layers:
        for _ in range(5):
            for indices in torch.randperm(len(images), generator=generator).split(64):
                optimizer.zero_grad()
                student_layers.clear()
                logits = student(images[indices])
                alignment = sum(
                    (attention(features) - maps[indices]).norm(dim=1).mean()
                    for features, maps in zip(student_layers, reference)
                )
                loss = F.cross_entropy(logits, labels[indices]) + 10 * alignment
                loss.backward()
                optimizer.step()


def nad(args):
    student = load_model(args.checkpoint, args.device, args.legacy)
    test_loader = paired_loader(official_test(args.data), "edge", workers=args.workers)
    rows = [dict(condition="before", **evaluate(student, test_loader, args.device))]
    if args.repaired_checkpoint:
        student = load_model(args.repaired_checkpoint, args.device)
    else:
        training, _ = split_samples(args.data)
        samples = CalibrationImages(calibration_samples(training))
        images, labels = next(iter(DataLoader(samples, batch_size=len(samples))))
        teacher = load_model(args.teacher, args.device)
        repair(student, teacher, images.to(args.device), labels.to(args.device))
    rows.append(dict(condition="NAD", **evaluate(student, test_loader, args.device)))
    write_rows(args.output, rows)
