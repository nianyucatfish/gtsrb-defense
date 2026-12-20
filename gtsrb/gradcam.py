"""Plot the three inputs used in the report's Grad-CAM example."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .data import Images, RESIZE, TARGET, TENSOR, jpeg, mark, split_samples
from .evaluate import load_model


def gradcam(args):
    _, validation = split_samples(args.data)
    image, label = Images(validation)[args.index]
    clean = RESIZE(image)
    marked = mark(clean, "edge")
    versions = (clean, marked, jpeg(marked, 50))
    checkpoints = (args.checkpoint, args.adaptive_checkpoint)
    figure, axes = plt.subplots(2, 3, figsize=(11, 8))
    try:
        for row, (name, checkpoint) in enumerate(zip(("Standard", "Adaptive"), checkpoints)):
            model = load_model(checkpoint, args.device, args.legacy)
            with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
                for column, (caption, version) in enumerate(zip(("Clean", "Marked", "Marked + Q50"), versions)):
                    tensor = TENSOR(version).unsqueeze(0).to(args.device)
                    with torch.no_grad():
                        prediction = model(tensor).argmax(1).item()
                    heatmap = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(TARGET)])[0]
                    overlay = show_cam_on_image(np.asarray(version, dtype=np.float32) / 255, heatmap, use_rgb=True)
                    axes[row, column].imshow(overlay)
                    axes[row, column].set_title(f"{name} · {caption} · predicted {prediction}")
                    axes[row, column].axis("off")
        figure.suptitle(f"Validation sample {args.index} · label {label} · target class {TARGET}")
        figure.tight_layout()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=200)
    finally:
        plt.close(figure)
