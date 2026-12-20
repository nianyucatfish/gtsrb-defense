"""Checkpoint handling and CA, ASR, and clean target-class error."""

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import PairedImages, TARGET
from .model import PreActResNet18


def load_model(checkpoint, device, legacy=False):
    model = PreActResNet18(num_classes=43).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=not legacy)
    model.load_state_dict(state.get("model", state))
    return model.eval()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total = non_target = correct = hits = false_target = 0
    for clean, marked, labels in loader:
        labels = labels.to(device)
        clean_pred = model(clean.to(device)).argmax(1)
        marked_pred = model(marked.to(device)).argmax(1)
        eligible = labels != TARGET
        total += labels.numel()
        non_target += eligible.sum().item()
        correct += (clean_pred == labels).sum().item()
        hits += ((marked_pred == TARGET) & eligible).sum().item()
        false_target += ((clean_pred == TARGET) & eligible).sum().item()
    return dict(total=total, non_target=non_target, correct=correct, hits=hits,
                false_target=false_target, CA=correct / total, ASR=hits / non_target,
                clean_target_error=false_target / non_target)


def paired_loader(images, trigger, quality=0, workers=2):
    return DataLoader(PairedImages(images, trigger, quality), batch_size=128, num_workers=workers)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
