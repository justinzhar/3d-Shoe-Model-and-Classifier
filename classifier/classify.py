"""Classify numbered shoe photos and join the results to the rack's GLB inventory."""
import argparse
import base64
import csv
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
from math import hypot, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

CAMERAS = ("gige1", "gige2", "gige3", "cam0", "cam1")
UNKNOWN = "unknown"
TYPES = ("running", "trail/hiking", "athletic sneaker", "casual sneaker",
         "court", "training", "basketball", "cleat", "dress", "boot", "sandal", UNKNOWN)
DEPARTMENTS = ("men", "women", "unisex", "kids", UNKNOWN)
FIELDS = ("id", "name", "model_file", "category", "sport_style", "style_status", "colors",
          "brand", "brand_status", "department", "size_us", "size_uk", "size_eu", "size_cm",
          "department_status", "size_estimate", "size_length_ratio", "size_length_mm",
          "size_estimate_status", "catalog_candidate", "catalog_score", "catalog_status",
          "catalog_department", "catalog_source", "label_status", "evidence", "source_views", "vision_status", "ai_style",
          "ai_colors", "ai_brand", "ai_logo_evidence", "label_candidate", "error")
VISUAL_SCHEMA = {
    "type": "object",
    "properties": {
        "style": {"type": "string", "enum": TYPES},
        "colors": {"type": "string"},
        "brand": {"type": "string"},
        "logo": {"type": "string"},
    },
    "required": ["style", "colors", "brand", "logo"],
}
LABEL_KEYS = ("department", "size_us", "size_uk", "size_eu", "size_cm", "transcription")
LABEL_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in LABEL_KEYS},
    "required": LABEL_KEYS,
}
PROMPT = (
    "Classify this one shoe from its photos. Ignore rack pieces. Give style, up to three "
    "comma-separated visible colors, brand, and short logo evidence. Use the brand only "
    "when you see its distinctive mark or word. Otherwise use unknown. Guess neither an exact "
    "product nor sport from color. Use athletic sneaker for an unclear sport style."
)
LABEL_PROMPT = (
    "Transcribe this shoe label. Copy US, UK, EU, and cm size only when each system and "
    "value are legible. For department use men, women, unisex, kids, or unknown. "
    "Use only explicitly printed words for department. Use unknown for unreadable values. "
    "Include a short verbatim transcription. Never estimate or convert a size."
)


def read_table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} needs columns: {', '.join(required)}")
        rows = {}
        for row in reader:
            shoe_id = (row["id"] or "").strip()
            if not re.fullmatch(r"[0-9]{2,4}", shoe_id) or shoe_id in rows:
                raise ValueError(f"Invalid or duplicate rack ID {shoe_id!r} in {path.name}")
            rows[shoe_id] = row
    return rows


def load_views(record, references, project):
    shoe_id = record["id"].strip()
    paths = {}
    for camera in CAMERAS:
        override = record.get(f"{camera}_reference")
        choices = [
            project / override if override else None,
            references / f"{shoe_id}-{camera}-masked.png",
            references / f"{shoe_id}-{camera}.png",
        ]
        for path in choices:
            if path and path.is_file():
                paths[camera] = path
                break
    return paths


def photo_panel(photos, size):
    tile_height = size // len(photos)
    panel = Image.new("RGB", (size, size), "#e2e2e2")
    for index, path in enumerate(photos):
        with Image.open(path) as original:
            view = ImageOps.exif_transpose(original).convert("RGBA")
        view.thumbnail((size - 12, tile_height - 8), Image.Resampling.LANCZOS)
        left = (size - view.width) // 2
        top = index * tile_height + (tile_height - view.height) // 2
        panel.paste(view, (left, top), view)
    buffer = io.BytesIO()
    panel.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def infer(args, photo, prompt, schema):
    options = {"temperature": 0, "seed": 31, "num_predict": 145, "num_ctx": 2048}
    if not args.gpu:
        options.update(num_gpu=0, num_thread=args.threads)
    payload = {
        "model": args.model, "stream": False, "prompt": prompt, "format": schema,
        "images": [photo], "options": options, "keep_alive": "2m",
    }
    endpoint = args.endpoint.rstrip("/") + "/api/generate"
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=args.timeout) as stream:
        result = json.load(stream)
    response = json.loads(result["response"])
    if result.get("done_reason") == "length" or not isinstance(response, dict):
        raise ValueError("Model returned an incomplete response")
    return response


def find_label(directory, shoe_id):
    if directory:
        for extension in (".jpg", ".jpeg", ".png", ".webp"):
            path = directory / f"{shoe_id}{extension}"
            if path.is_file():
                return path
    return None


def verified_label(row, label):
    department = (label.get("department") or "").strip().lower()
    if department in DEPARTMENTS:
        row["department"] = department
    for system in ("us", "uk", "eu", "cm"):
        size_key = f"size_{system}"
        row[size_key] = (label.get(size_key) or "").strip() or UNKNOWN
    if any(row.get(key, UNKNOWN) != UNKNOWN for key in LABEL_KEYS[:-1]):
        row["label_status"] = "verified input"
        note = (label.get("evidence") or "").strip()
        if note:
            row["evidence"] = f"{row['evidence']} {note}".strip()


def estimate_sizes(rack, anchor):
    lengths = {}
    for shoe_id, record in rack.items():
        try:
            hx, hy, tx, ty = (float(record[f"gige2_{key}"])
                              for key in ("heel_x", "heel_y", "toe_x", "toe_y"))
            length = hypot(tx - hx, ty - hy)
            if isfinite(length) and length > 0:
                lengths[shoe_id] = length
        except (KeyError, TypeError, ValueError):
            continue
    scale = None
    if anchor:
        shoe_id, separator, millimeters = anchor.partition("=")
        if not separator or shoe_id not in lengths:
            raise ValueError("--scale-reference needs an ID with overhead coordinates, e.g. 11=290")
        value = float(millimeters)
        if not isfinite(value) or value <= 0:
            raise ValueError("Reference length must be positive millimeters")
        scale = value / lengths[shoe_id]
    if not lengths:
        return {}
    typical = median(lengths.values())
    estimates = {}
    for shoe_id, length in lengths.items():
        ratio = length / typical
        category = "mid-range"
        if ratio < 0.95:
            category = "shorter"
        elif ratio > 1.05:
            category = "longer"
        estimates[shoe_id] = {
            "size_estimate": category,
            "size_length_ratio": round(ratio, 4),
            "size_length_mm": round(length * scale) if scale is not None else UNKNOWN,
            "size_estimate_status": "calibrated exterior length estimate" if scale is not None else "relative overhead length",
        }
    return estimates


def normalize_size_text(text):
    text = text.replace(",", ".")
    return re.sub(r"(\d+)\s*(?:1/2|½)(?!\d)", r"\1.5", text)


def label_candidate(result):
    fields = {key: str(result.get(key, UNKNOWN)).strip().lower() for key in LABEL_KEYS}
    text = normalize_size_text(fields["transcription"])
    if fields["department"] not in DEPARTMENTS or not re.search(
        rf"\b{re.escape(fields['department'])}(?:['’]s|s)?\b", text, flags=re.IGNORECASE
    ):
        fields["department"] = UNKNOWN
    for system in ("us", "uk", "eu", "cm"):
        key = f"size_{system}"
        value = normalize_size_text(fields[key])
        if not re.fullmatch(r"[0-9]{1,2}(?:\.[0-9]{1,2})?", value) or not re.search(
            rf"\b{system}\s*[:=\-]?\s*{re.escape(value)}(?![\d.])", text
        ):
            fields[key] = UNKNOWN
        else:
            fields[key] = value
    return fields


def classify(args, rack, inventory, review, labels, references, size, matcher):
    shoe_id = rack["id"].strip()
    views = load_views(rack, references, args.batch.resolve().parents[1])
    row = dict.fromkeys(FIELDS, "")
    row.update(id=shoe_id, name=rack["name"], model_file=inventory.get("file", "").replace("\\", "/"),
               category=UNKNOWN, sport_style=UNKNOWN, style_status="unknown", brand=UNKNOWN,
               brand_status="unknown", department=UNKNOWN, size_us=UNKNOWN, size_uk=UNKNOWN,
               size_eu=UNKNOWN, size_cm=UNKNOWN, label_status="unknown", department_status="unknown",
               size_estimate=UNKNOWN, size_estimate_status="no overhead measurement",
               size_length_mm=UNKNOWN, catalog_status="disabled", catalog_department=UNKNOWN,
               source_views="; ".join(path.name for path in views.values()),
               vision_status="skipped" if args.review_only else "no source photos")
    for field in ("category", "sport_style", "style_status", "colors", "brand", "brand_status", "evidence"):
        if review.get(field):
            row[field] = review[field]
    verified_label(row, labels)

    row.update(size)
    if row["department"] != UNKNOWN:
        row["department_status"] = "verified input"
    errors = []
    if matcher is not None:
        try:
            row.update(matcher.match(views))
            if row["department"] == UNKNOWN and row["catalog_department"] != UNKNOWN:
                row["department"] = row["catalog_department"]
                row["department_status"] = "likely product match"
        except (OSError, ValueError, KeyError) as error:
            row["catalog_status"] = "error"
            errors.append(f"product matching: {error}")
    if views and not args.review_only:
        preferred = rack.get("preferred_camera")
        order = dict.fromkeys((preferred, *CAMERAS))
        cameras = [key for key in order if key in views][:2]
        try:
            panel = photo_panel([views[key] for key in cameras], 480)
            prediction = infer(args, panel, PROMPT, VISUAL_SCHEMA)
            row.update(vision_status="needs review", ai_style=prediction.get("style", UNKNOWN),
                       ai_colors=prediction.get("colors", ""), ai_brand=prediction.get("brand", UNKNOWN),
                       ai_logo_evidence=prediction.get("logo", ""))
        except (OSError, ValueError, KeyError) as error:
            row["vision_status"] = "error"
            errors.append(f"visual inference: {error}")
    label_path = find_label(args.label_photos, shoe_id)
    if label_path:
        try:
            label = infer(args, photo_panel([label_path], 896), LABEL_PROMPT, LABEL_SCHEMA)
            candidate = label_candidate(label)
            row["label_candidate"] = candidate
            if row["department_status"] != "verified input" and candidate["department"] != UNKNOWN:
                row["department"] = candidate["department"]
                row["department_status"] = "tag reading needs review"
            has_sizes = False
            for key in LABEL_KEYS[1:-1]:
                if row[key] == UNKNOWN and candidate[key] != UNKNOWN:
                    row[key] = candidate[key]
                    has_sizes = True
            if has_sizes and row["label_status"] == "verified input":
                row["label_status"] = "mixed verified and tag readings"
            elif row["label_status"] != "verified input":
                row["label_status"] = "tag reading needs review"
        except (OSError, ValueError, KeyError) as error:
            errors.append(f"label inference: {error}")
    row["error"] = " | ".join(errors)
    return row


def write_result(out, rows, model):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("shoe-catalog.csv", "shoe-catalog.json"):
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=out,
                                delete=False) as stream:
            temporary = Path(stream.name)
            if name.endswith(".json"):
                json.dump({"schema_version": 2, "vision_model": model, "shoes": rows},
                          stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            else:
                writer = csv.DictWriter(stream, FIELDS)
                writer.writeheader()
                for row in rows:
                    csv_row = row.copy()
                    if isinstance(csv_row["label_candidate"], dict):
                        csv_row["label_candidate"] = json.dumps(csv_row["label_candidate"], ensure_ascii=False)
                    writer.writerow(csv_row)
        os.replace(temporary, out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="Folder with rack-shoes.csv and references/")
    parser.add_argument("--out", type=Path, required=True, help="Destination for shoe-catalog.csv and JSON")
    parser.add_argument("--review", type=Path, help="Optional visually reviewed attributes CSV")
    parser.add_argument("--verified-labels", type=Path, help="Optional verified size/department CSV")
    parser.add_argument("--label-photos", type=Path, help="Folder with tag photos named 01.jpg, etc.")
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run selected IDs, e.g. 03 11 20")
    parser.add_argument("--review-only", "--sizing-only", action="store_true", help="Skip Ollama exterior style and brand prompts")
    parser.add_argument("--product-catalog", type=Path, help="Override the built-in labeled product reference catalog")
    parser.add_argument("--no-product-catalog", action="store_true", help="Skip image-based product matching")
    parser.add_argument("--scale-reference", metavar="ID=MM", help="Known exterior heel-to-toe length of one rack shoe")
    parser.add_argument("--model", default="llava:latest")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--gpu", action="store_true", help="Let Ollama use the GPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180, help="Seconds per Ollama request")
    args = parser.parse_args()
    rack = read_table(args.batch / "rack-shoes.csv", ("id", "name"))
    if not rack:
        parser.error("rack-shoes.csv contains no shoes")
    selected = set(args.only or rack)
    if selected - rack.keys():
        parser.error(f"Unknown rack IDs: {', '.join(sorted(selected - rack.keys()))}")
    inventory_path = args.batch / "inventory.csv"
    inventory = read_table(inventory_path, ("id", "file")) if inventory_path.is_file() else {}
    vision_model = None if args.review_only and not args.label_photos else args.model
    if vision_model:
        try:
            with urllib.request.urlopen(args.endpoint.rstrip("/") + "/api/tags", timeout=5) as response:
                installed = {entry["name"] for entry in json.load(response)["models"]}
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"Ollama is unavailable at {args.endpoint}: {error}")
        if args.model not in installed:
            parser.error(f"Ollama model {args.model!r} is unavailable. Run ollama pull {args.model}")
    sizes = estimate_sizes(rack, args.scale_reference)
    matcher = None
    product_path = args.product_catalog or Path(__file__).with_name("product-catalog.json")
    if not args.no_product_catalog and (args.product_catalog or product_path.is_file()):
        try:
            from product_match import CatalogMatcher
            matcher = CatalogMatcher(product_path)
        except ImportError as error:
            parser.error(f"Product matching requires numpy, torch and torchvision: {error}")
    reviewed = read_table(args.review, ("id",)) if args.review else {}
    labels = read_table(args.verified_labels, ("id",)) if args.verified_labels else {}
    rows = []
    for shoe_id, record in rack.items():
        if shoe_id not in selected:
            continue
        row = classify(args, record, inventory.get(shoe_id, {}), reviewed.get(shoe_id, {}),
                       labels.get(shoe_id, {}), args.batch / "references",
                       sizes.get(shoe_id, {}), matcher)
        rows.append(row)
        print(f"{shoe_id}  {row['vision_status']}" + (f"  {row['error']}" if row["error"] else ""), flush=True)
    write_result(args.out, rows, vision_model)
    print(f"Wrote {len(rows)} records to {args.out}", flush=True)
    return 1 if any(row["error"] for row in rows) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))



