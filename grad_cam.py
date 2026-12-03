"""Grad-CAM heatmaps for trained ResNet50 / EfficientNet-B0 checkpoints.

Grad-CAM highlights the image regions that pushed the model toward a class.
For this project the question is: does the heat sit on the tumor, or on things
that only identify the source dataset (skull, borders, background, brightness)?

Grid mode (default): a few held-out test slices per class, one image grid per
model, the same slices for every model so the grids can be compared directly.

    python grad_cam.py --checkpoints outputs/resnet50_best.pt outputs/efficientnet_b0_best.pt
    python grad_cam.py --checkpoints outputs/*_best.pt --per_class 6 --data_dir data_real

Saves, per model, to --output_dir (default outputs/):
    gradcam_<model>.png        rows = true class, columns = sample slices
    gradcam_<model>_stats.csv  per slice: prediction, confidence, share of the
                               heat on background pixels and on the outer
                               border of the brain

Single-image mode (the old behaviour):

    python grad_cam.py --checkpoints outputs/resnet50_best.pt --image path/to/slice.jpg

Target layers: ResNet50 -> layer4[-1] (last bottleneck block, 7x7x2048);
EfficientNet-B0 -> features[-1] (last 1x1 conv block, 7x7x1280).

Grad-CAM is a qualitative tool: it shows where the evidence came from, not
whether that evidence is clinically meaningful.
"""

import argparse
import csv
import glob
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from data_loader import IMG_SIZE, get_transforms, patient_id
from model import CLASSIFIER_ATTR, build_model

OUTPUT_DIR = "outputs"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
BACKGROUND_LEVEL = 10      # grayscale value below which a pixel counts as background
BORDER_WIDTH = 12          # pixels: width of the brain-edge ring used for the border share


def target_layer(model, model_name):
    """Last convolutional block, the usual Grad-CAM layer."""
    if model_name.startswith("resnet"):
        return model.layer4[-1]
    if model_name.startswith("efficientnet"):
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target layer defined for '{model_name}'")


def load_checkpoint(path, device, model_name=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model_name = checkpoint.get("model_name", model_name)
    if model_name is None:
        raise ValueError(f"{path} has no 'model_name' field; pass --model")
    class_names = checkpoint["class_names"]
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), model_name, class_names


class GradCAM:
    """Grad-CAM on one layer of a model. Call it with a single image tensor."""

    def __init__(self, model, layer):
        self.model = model
        self.layer = layer

    def __call__(self, image_tensor, target_index=None):
        store = {}

        def hook(_module, _inputs, output):
            store["activation"] = output
            output.register_hook(lambda grad: store.setdefault("gradient", grad))

        handle = self.layer.register_forward_hook(hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(image_tensor)
                probs = torch.softmax(logits, dim=1)[0]
                predicted = int(probs.argmax())
                target = predicted if target_index is None else int(target_index)
                logits[0, target].backward()
        finally:
            handle.remove()

        weights = store["gradient"].mean(dim=(2, 3), keepdim=True)
        cam = (weights * store["activation"]).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear",
                            align_corners=False)[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, predicted, target, probs.detach().cpu().numpy()


def load_slice(path):
    """(grayscale uint8 array at model size, normalized 1x3xHxW tensor)."""
    image = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    tensor = get_transforms(train=False)(image).unsqueeze(0)
    return gray, tensor


def heat_shares(cam, gray):
    """Fraction of the total heat on (a) background and (b) the outer brain border.

    High values on either mean the model is looking at the image frame or the
    edge of the head rather than inside the brain, which is a shortcut warning.
    """
    total = cam.sum() + 1e-8
    background = gray < BACKGROUND_LEVEL
    brain = ndimage.binary_fill_holes(~background)
    border = brain & ~ndimage.binary_erosion(brain, iterations=BORDER_WIDTH)
    return float(cam[background].sum() / total), float(cam[border].sum() / total)


def sample_test_files(data_dir, class_names, per_class, seed):
    """per_class random slices from each Testing/<class>/ folder, one patient each
    where possible so the grid isn't eight neighbouring slices of one scan."""
    rng = random.Random(seed)  # noqa: S311 -- sampling, not security
    files = {}
    for cls in class_names:
        paths = sorted(p for p in glob.glob(os.path.join(data_dir, "Testing", cls, "*"))
                       if p.lower().endswith(IMAGE_EXTENSIONS))
        rng.shuffle(paths)
        chosen, seen = [], set()
        for path in paths:  # first pass: one slice per patient
            patient = patient_id(path)
            if patient not in seen:
                seen.add(patient)
                chosen.append(path)
            if len(chosen) == per_class:
                break
        for path in paths:  # top up if there are fewer patients than per_class
            if len(chosen) == per_class:
                break
            if path not in chosen:
                chosen.append(path)
        files[cls] = chosen
    return files


def overlay(ax, gray, cam, alpha=0.45):
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax.imshow(cam, cmap="jet", alpha=alpha, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])


def run_grid(model, model_name, class_names, files, device, output_dir):
    cam_fn = GradCAM(model, target_layer(model, model_name))
    rows = [cls for cls in class_names if files.get(cls)]
    n_cols = max(len(files[cls]) for cls in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.3 * n_cols, 2.6 * len(rows)),
                             squeeze=False)
    stats = []
    for r, cls in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if c >= len(files[cls]):
                ax.axis("off")
                continue
            path = files[cls][c]
            gray, tensor = load_slice(path)
            cam, pred, _, probs = cam_fn(tensor.to(device))
            bg_share, border_share = heat_shares(cam, gray)
            correct = class_names[pred] == cls
            overlay(ax, gray, cam)
            ax.set_title(f"pred {class_names[pred]} {probs[pred]:.2f}",
                         fontsize=8, color="black" if correct else "red")
            if c == 0:
                ax.set_ylabel(f"true: {cls}", fontsize=10)
            stats.append({
                "model": model_name, "path": path, "true": cls,
                "pred": class_names[pred], "confidence": f"{probs[pred]:.4f}",
                "correct": int(correct), "heat_on_background": f"{bg_share:.4f}",
                "heat_on_brain_border": f"{border_share:.4f}",
            })
    fig.suptitle(f"Grad-CAM: {model_name} (target = predicted class; red title = wrong)",
                 fontsize=12)
    fig.tight_layout()
    out_png = os.path.join(output_dir, f"gradcam_{model_name}.png")
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    out_csv = os.path.join(output_dir, f"gradcam_{model_name}_stats.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)

    print(f"\n{model_name}: saved {out_png} and {out_csv}")
    print("  mean share of heat on background / brain border (lower = more inside the brain):")
    for cls in rows:
        bg = np.mean([float(s["heat_on_background"]) for s in stats if s["true"] == cls])
        border = np.mean([float(s["heat_on_brain_border"]) for s in stats if s["true"] == cls])
        print(f"    {cls:<12} background {bg:5.1%}   border {border:5.1%}")


def run_single(model, model_name, class_names, image_path, target_class, device, output):
    cam_fn = GradCAM(model, target_layer(model, model_name))
    if target_class is None:
        target_index = None
    elif target_class in class_names:
        target_index = class_names.index(target_class)
    else:
        try:
            target_index = int(target_class)
        except ValueError:
            raise ValueError(f"Unknown --target_class '{target_class}'; use one of "
                             f"{class_names} or an index") from None
        if not 0 <= target_index < len(class_names):
            raise ValueError(f"Target index must be between 0 and {len(class_names) - 1}.")

    gray, tensor = load_slice(image_path)
    cam, pred, target, probs = cam_fn(tensor.to(device), target_index)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("input")
    axes[0].axis("off")
    overlay(axes[1], gray, cam)
    axes[1].set_title(f"Grad-CAM for {class_names[target]}")
    fig.suptitle(f"{model_name}: predicted {class_names[pred]} ({probs[pred]:.2f})")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"{model_name}: predicted {class_names[pred]} ({probs[pred]:.4f}); "
          f"Grad-CAM target {class_names[target]} ({probs[target]:.4f}) -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", "--checkpoint", nargs="+", required=True,
                        help="One or more *_best.pt files (ResNet50 and/or EfficientNet-B0)")
    parser.add_argument("--data_dir", default="data_real",
                        help="Folder with Testing/<class>/ slices (grid mode)")
    parser.add_argument("--per_class", type=int, default=6,
                        help="Test slices per class in the grid")
    parser.add_argument("--seed", type=int, default=0,
                        help="Change to draw a different set of slices")
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--image", default=None,
                        help="Single-image mode: explain just this slice")
    parser.add_argument("--target_class", default=None,
                        help="Single-image mode: class name or index (default: predicted)")
    parser.add_argument("--model", default=None, choices=sorted(CLASSIFIER_ATTR),
                        help="Architecture, only for old checkpoints without 'model_name'")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    files = None

    for checkpoint_path in args.checkpoints:
        model, model_name, class_names = load_checkpoint(checkpoint_path, device, args.model)
        if args.image:
            output = os.path.join(args.output_dir, f"gradcam_{model_name}_single.png")
            run_single(model, model_name, class_names, args.image, args.target_class,
                       device, output)
            continue
        if files is None:  # same slices for every model
            files = sample_test_files(args.data_dir, class_names, args.per_class, args.seed)
            missing = [cls for cls in class_names if not files[cls]]
            if len(missing) == len(class_names):
                raise FileNotFoundError(
                    f"No test images under {args.data_dir}/Testing/<class>/ for "
                    f"classes {class_names}.")
            if missing:
                print(f"Warning: no test slices for {missing}; those rows are left out.")
        run_grid(model, model_name, class_names, files, device, args.output_dir)


if __name__ == "__main__":
    main()
