"""
Evaluation script -- run this on the held-out Testing/ set after training.

Usage:
    python evaluate.py --checkpoint outputs/resnet50_best.pt
    python evaluate.py --checkpoint outputs/efficientnet_b0_best.pt

Every run writes these to --output_dir (default outputs/), prefixed with the
model name:
    <model>_confusion_matrix.png      counts and row-normalized (recall) side by side
    <model>_confusion_matrix.csv      raw counts, rows = true class, cols = predicted
    <model>_classification_report.txt sklearn per-class precision/recall/F1 + summary
    <model>_classification_report.json same numbers, machine readable
    <model>_predictions.csv           one row per test slice (path, true, pred, confidence)

Accuracy alone hides weak classes when the test set is imbalanced, so the
summary also reports balanced accuracy (mean per-class recall) and macro F1.

The architecture is read from the checkpoint's "model_name" field (saved by
train.py), so --model does not normally need to be passed -- it's only there
as a fallback for older checkpoints that predate that field.
"""

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              classification_report, confusion_matrix,
                              f1_score, precision_recall_fscore_support)

from data_loader import get_dataloaders, load_manifest, source_lookup
from model import build_model, CLASSIFIER_ATTR

OUTPUT_DIR = "outputs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default="data_real")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default=OUTPUT_DIR,
                         help="Folder for the confusion matrix, per-class report "
                              "and predictions (default: outputs)")
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Optional path for saving overall and per-class metrics as CSV",
    )
    parser.add_argument("--model", default=None, choices=sorted(CLASSIFIER_ATTR),
                         help="Override architecture if the checkpoint has no "
                              "'model_name' field (older checkpoints only)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, class_names = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    class_names = checkpoint.get("class_names", class_names)
    # Labels come from the Testing/ folder order; they must mean the same classes
    # the checkpoint was trained on, or every metric is silently mislabeled.
    if test_loader.dataset.classes != class_names:
        raise ValueError(
            f"Testing/ classes {test_loader.dataset.classes} do not match the "
            f"checkpoint's classes {class_names}."
        )
    model_name = checkpoint.get("model_name", args.model)
    if model_name is None:
        raise ValueError(
            "Checkpoint has no 'model_name' field; pass --model explicitly "
            "(resnet50 or efficientnet_b0)."
        )

    model = build_model(model_name, num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds, all_labels, all_conf = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1).cpu()
            conf, preds = probs.max(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_conf.extend(conf.tolist())

    label_ids = list(range(len(class_names)))
    acc = accuracy_score(all_labels, all_preds)
    # Note: balanced accuracy averages recall over classes present in the test set,
    # macro F1 over all label_ids (an absent class contributes 0).
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, labels=label_ids, average="macro",
                        zero_division=0)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    report_text = classification_report(all_labels, all_preds, labels=label_ids,
                                         target_names=class_names, digits=4,
                                         zero_division=0)
    report_dict = classification_report(all_labels, all_preds, labels=label_ids,
                                        target_names=class_names, output_dict=True,
                                        zero_division=0)

    summary = (
        f"=== {model_name} results on Testing/ set (n={len(all_labels)}) ===\n"
        f"Accuracy:             {acc:.4f}\n"
        f"Balanced accuracy:    {balanced_acc:.4f}   (mean per-class recall)\n"
        f"Macro F1:             {macro_f1:.4f}   (every class weighted equally)\n"
        f"Precision (weighted): {precision:.4f}\n"
        f"Recall (weighted):    {recall:.4f}\n"
        f"F1 (weighted):        {f1:.4f}\n"
    )
    print("\n" + summary)
    print("Per-class report:")
    print(report_text)

    os.makedirs(args.output_dir, exist_ok=True)
    prefix = os.path.join(args.output_dir, model_name)

    with open(f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"checkpoint: {args.checkpoint}\ndata_dir: {args.data_dir}\n\n")
        f.write(summary + "\nPer-class report:\n" + report_text)
    report_dict["balanced_accuracy"] = balanced_acc
    report_dict["macro_f1"] = macro_f1
    report_dict["model"] = model_name
    report_dict["checkpoint"] = args.checkpoint
    with open(f"{prefix}_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    paths = [path for path, _ in test_loader.dataset.samples]
    with open(f"{prefix}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "confidence", "correct"])
        rows = zip(paths, all_labels, all_preds, all_conf, strict=True)
        for path, label, pred, conf in rows:
            writer.writerow([path, class_names[label], class_names[pred],
                             f"{conf:.4f}", int(label == pred)])
    print(f"Per-class report saved to {prefix}_classification_report.txt/.json")
    print(f"Per-slice predictions saved to {prefix}_predictions.csv")

    if args.output_csv:
        class_precision, class_recall, class_f1, class_support = (
            precision_recall_fscore_support(
                all_labels,
                all_preds,
                labels=range(len(class_names)),
                average=None,
                zero_division=0,
            )
        )
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "model", "scope", "class", "accuracy", "balanced_accuracy",
                    "macro_f1", "precision", "recall", "f1", "support",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "model": model_name,
                "scope": "overall",
                "accuracy": acc,
                "balanced_accuracy": balanced_acc,
                "macro_f1": macro_f1,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": len(all_labels),
            })
            for index, class_name in enumerate(class_names):
                writer.writerow({
                    "model": model_name,
                    "scope": "class",
                    "class": class_name,
                    "precision": class_precision[index],
                    "recall": class_recall[index],
                    "f1": class_f1[index],
                    "support": class_support[index],
                })
        print(f"Metrics CSV saved to {args.output_csv}")

    # Per-source breakdown: a source the model does much better on than the others
    # is a sign it recognises that dataset rather than the disease.
    if load_manifest(args.data_dir):
        source_of = source_lookup(args.data_dir)
        by_source = {}
        for path, label, pred in zip(paths, all_labels, all_preds, strict=True):
            key = (source_of(path), class_names[label])
            hits, n = by_source.get(key, (0, 0))
            by_source[key] = (hits + (label == pred), n + 1)
        print("\nRecall by source (test set):")
        for (source, cls), (hits, n) in sorted(by_source.items()):
            print(f"  {source:<16} {cls:<12} {hits / n:6.1%}  (n={n})")

    # Confusion matrix: raw counts (CSV + left panel) and row-normalized
    # (right panel, the diagonal is each class's recall).
    cm = confusion_matrix(all_labels, all_preds, labels=label_ids)
    with open(f"{prefix}_confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *class_names])
        for name, row in zip(class_names, cm, strict=True):
            writer.writerow([name, *row.tolist()])

    row_totals = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / row_totals.clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title("Counts")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                ax=axes[1], xticklabels=class_names, yticklabels=class_names)
    axes[1].set_title("Row-normalized (diagonal = recall)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle(f"Confusion matrix: {model_name}  |  acc {acc:.3f}  "
                 f"balanced acc {balanced_acc:.3f}  macro F1 {macro_f1:.3f}")
    fig.tight_layout()
    cm_path = f"{prefix}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix saved to {cm_path} (+ raw counts in .csv)")


if __name__ == "__main__":
    main()
