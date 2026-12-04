"""Train or run a lightweight athletic-vs-casual classifier on numbered rack crops."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

from classify import CAMERAS, load_views, read_table

CLASSES = ("casual", "athletic")


def get_features(batch):
    torch.set_num_threads(3)
    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    model = resnet18(weights=weights).eval()
    model.fc = torch.nn.Identity()
    rack = read_table(batch / "rack-shoes.csv", ("id", "name"))
    features = {}
    for shoe_id, row in rack.items():
        views = load_views(row, batch / "references", batch.resolve().parents[1])
        tensors = []
        for camera in CAMERAS[:3]:
            if camera not in views:
                continue
            with Image.open(views[camera]) as source:
                shoe = ImageOps.exif_transpose(source).convert("RGBA")
            shoe.thumbnail((208, 208), Image.Resampling.LANCZOS)
            panel = Image.new("RGB", (224, 224), (205, 205, 205))
            panel.paste(shoe, ((224 - shoe.width) // 2, (224 - shoe.height) // 2), shoe)
            tensors.append(preprocess(panel))
        if tensors:
            with torch.inference_mode():
                vectors = model(torch.stack(tensors))
                average = torch.nn.functional.normalize(vectors).mean(dim=0)
                features[shoe_id] = torch.nn.functional.normalize(average, dim=0).numpy()
    return features


def fit(features, targets):
    # Equal total weight for each class limits the effect of the imbalanced rack.
    class_counts = np.bincount(targets, minlength=2)
    if min(class_counts) == 0:
        raise ValueError("Both categories are required for training")
    weights = 1 / class_counts[targets].astype(float)
    center = np.average(features, axis=0, weights=weights)
    centered = features - center
    design = centered * np.sqrt(weights)[:, None]
    y = (targets * 2 - 1) * np.sqrt(weights)
    coefficients = design.T @ np.linalg.solve(design @ design.T + 0.025 * np.eye(len(y)), y)
    return coefficients, -float(center @ coefficients)


def predict(vector, coefficients, intercept):
    margin = float(vector @ coefficients + intercept)
    return CLASSES[int(margin >= 0)], round(margin, 4)


def train(features, reviewed):
    ids = [shoe_id for shoe_id in features if reviewed.get(shoe_id, {}).get("category") in CLASSES]
    X = np.stack([features[shoe_id] for shoe_id in ids])
    y = np.array([CLASSES.index(reviewed[shoe_id]["category"]) for shoe_id in ids])
    if min(np.bincount(y, minlength=2)) < 2:
        raise ValueError("Leave-one-shoe-out evaluation requires at least two shoes per class")
    results = []
    for index, shoe_id in enumerate(ids):
        mask = np.arange(len(ids)) != index
        prediction, margin = predict(X[index], *fit(X[mask], y[mask]))
        results.append({"id": shoe_id, "reviewed_category": CLASSES[y[index]],
                        "held_out_prediction": prediction, "margin": margin})
    coefficients, intercept = fit(X, y)
    head = {"feature_model": "ResNet18_Weights.IMAGENET1K_V1", "classes": CLASSES,
            "weights": coefficients.tolist(), "intercept": intercept}
    metrics = {"evaluation": "leave one rack shoe out, including all of its photos",
               "evaluated": len(results), "correct": 0, "per_category": {}, "shoes": results}
    for category in CLASSES:
        subset = [row for row in results if row["reviewed_category"] == category]
        correct = sum(row["held_out_prediction"] == category for row in subset)
        metrics["per_category"][category] = {"correct": correct, "total": len(subset)}
        metrics["correct"] += correct
    return head, metrics


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train-review", type=Path)
    mode.add_argument("--head", type=Path)
    args = parser.parse_args()
    features = get_features(args.batch)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.train_review:
        head, metrics = train(features, read_table(args.train_review, ("id", "category")))
        dump(args.out / "athletic-category-head.json", head)
        dump(args.out / "held-out-evaluation.json", metrics)
        print(f"Leave-one-shoe-out: {metrics['correct']}/{metrics['evaluated']}")
    else:
        head = json.loads(args.head.read_text(encoding="utf-8"))
    coefficients = np.array(head["weights"])
    with (args.out / "category-predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "predicted_category", "margin"))
        rack = read_table(args.batch / "rack-shoes.csv", ("id", "name"))
        for shoe_id in rack:
            prediction = predict(features[shoe_id], coefficients, head["intercept"]) if shoe_id in features else ("unknown", "")
            writer.writerow((shoe_id, *prediction))


if __name__ == "__main__":
    main()
