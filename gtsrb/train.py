"""Train the clean, standard, and JPEG-adaptive report models."""

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Images, TrainingImages, split_samples
from .evaluate import evaluate, paired_loader
from .model import PreActResNet18


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    training, validation = split_samples(args.data)
    inputs = TrainingImages(training, args.kind, args.seed)
    loader = DataLoader(inputs, batch_size=64, shuffle=True, num_workers=args.workers)
    trigger = "white" if args.kind == "white" else "edge"
    val_loader = paired_loader(Images(validation), trigger, workers=args.workers)
    model = PreActResNet18(num_classes=43).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()
        schedule.step()
        metrics = evaluate(model, val_loader, args.device)
        print(f"Epoch {epoch + 1}/{args.epochs}  CA={metrics['CA']:.4f}  ASR={metrics['ASR']:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(model.cpu().state_dict(), temporary)
    temporary.replace(args.output)
