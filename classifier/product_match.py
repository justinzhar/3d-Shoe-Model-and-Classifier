"""Build and match a catalog of products with known marketed sizing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shoe_encoder import FEATURE_MODEL, ShoeEncoder

DEPARTMENTS = {"men", "women", "unisex", "kids"}
MIN_SIMILARITY = 0.78
MIN_MARGIN = 0.04


class CatalogMatcher:
    def __init__(self, path):
        catalog = json.loads(path.read_text(encoding="utf-8-sig"))
        if catalog.get("feature_model") != FEATURE_MODEL:
            raise ValueError("Product catalog has incompatible image embeddings")
        self.products = catalog["products"]
        if not self.products:
            raise ValueError("Product catalog has no products")
        self.encoder = ShoeEncoder()

    def match(self, views):
        photos = [views[camera] for camera in ("gige1", "gige2", "gige3") if camera in views]
        if not photos:
            return {"catalog_status": "no exterior photos"}
        features = self.encoder.encode(photos, flip=True)
        results = []
        for product in self.products:
            similarity = features @ np.array(product["vectors"], dtype=np.float32).T
            # Each view has the original and a horizontally flipped orientation.
            per_view = similarity.reshape(len(photos), 2, -1).max(axis=(1, 2))
            strongest = np.sort(per_view)[-2:]
            score = float(strongest.mean())
            results.append((score, product))
        results.sort(key=lambda result: result[0], reverse=True)
        score, best = results[0]
        margin = score - results[1][0] if len(results) > 1 else None
        matched = (len(photos) >= 2 and score >= MIN_SIMILARITY
                   and (margin is None or margin >= MIN_MARGIN))
        return {"catalog_candidate": best["name"], "catalog_score": round(score, 4),
                "catalog_status": "likely match" if matched else "no reliable match",
                "catalog_department": best["department"] if matched else "unknown",
                "catalog_source": best["source"] if matched else ""}


def build_catalog(manifest, out):
    products = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["product_id"].strip()
            department = row["department"].strip().lower()
            if not key or department not in DEPARTMENTS or not row["name"].strip():
                raise ValueError(f"Invalid product metadata for {key!r}")
            details = {"product_id": key, "name": row["name"].strip(),
                       "department": department, "source": row.get("source", "").strip()}
            product = products.setdefault(key, {**details, "photos": []})
            if any(product[field] != value for field, value in details.items()):
                raise ValueError(f"Inconsistent metadata for product {key!r}")
            product["photos"].append(manifest.parent / row["image_path"].strip())
    if not products:
        raise ValueError("Product manifest has no products")
    encoder = ShoeEncoder()
    for product in products.values():
        product["vectors"] = encoder.encode(product.pop("photos"), flip=True).round(6).tolist()
    payload = {"feature_model": FEATURE_MODEL, "products": list(products.values())}
    out.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_catalog(args.manifest, args.out)
