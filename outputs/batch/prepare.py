"""Prepare repeatable shoe masks from camera annotations."""
import argparse
import csv
import os
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BATCH = Path(os.environ.get("SHOE_BATCH_DIR", ROOT / "outputs/batch")).resolve()
CAPTURE = Path(os.environ.get("SHOE_CAPTURE_DIR", ROOT / "work")).resolve()
CAMERAS = ("gige1", "gige2", "gige3", "cam0", "cam1")
CAPTURE_WIDTH = 1600
RNG_SEED = 0


def load_records():
    with (BATCH / "rack-shoes.csv").open(newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))
    ids = set()
    for record in records:
        key = record.get("id", "")
        name = record.get("name", "")
        if not re.fullmatch(r"[0-9]{2,4}", key) or key in ids:
            raise ValueError(f"Invalid or duplicate shoe ID: {key!r}")
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError(f"Invalid shoe name: {name!r}")
        ids.add(key)
    if not records:
        raise ValueError("The rack manifest is empty.")
    return records


def reference(record, camera):
    override = record.get(f"{camera}_reference")
    suffix = "-masked" if record.get(f"{camera}_clip") else ""
    path = ROOT / override if override else None
    if path is None or not path.is_file():
        path = BATCH / "references" / f"{record['id']}-{camera}{suffix}.png"
    return path, float(record.get(f"{camera}_angle") or 0)


def shoe_mask(source, coordinates):
    scale = source.shape[1] / CAPTURE_WIDTH
    heel = np.array(coordinates[:2], dtype=float) * scale
    toe = np.array(coordinates[2:4], dtype=float) * scale
    width = coordinates[4] * scale
    axis = heel - toe
    length = np.linalg.norm(axis)
    axis /= length
    cross = np.array([-axis[1], axis[0]])
    center = (heel + toe) / 2
    radius = int(np.ceil(length * .57 + width * .96))
    x1, y1 = np.maximum(0, np.floor(center - radius).astype(int))
    x2, y2 = np.minimum(source.shape[1::-1], np.ceil(center + radius).astype(int))
    rgb = source[y1:y2, x1:x2].copy()
    yy, xx = np.mgrid[y1:y2, x1:x2]
    dx, dy = xx - center[0], yy - center[1]
    along = (dx * axis[0] + dy * axis[1]) / (length * .5)
    across = (dx * cross[0] + dy * cross[1]) / width
    ellipse = along**2 + across**2
    # Permit the mask to reach past the seeds for the heel and toe.
    envelope = (np.maximum(np.abs(along) - .60, 0) / .55)**2 + (across / 1.10)**2 < 1
    mask = np.full(rgb.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    mask[envelope] = cv2.GC_PR_BGD
    mask[ellipse < 1] = cv2.GC_PR_FGD
    mask[ellipse < .35] = cv2.GC_FGD
    cv2.setRNGSeed(RNG_SEED)
    cv2.grabCut(rgb, mask, None, np.zeros((1, 65)), np.zeros((1,65)), 5, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("segmentation returned no foreground")
    alpha = np.zeros_like(fg)
    cv2.drawContours(alpha, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    image = Image.fromarray(np.dstack((rgb, alpha)))
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    image = image.crop(image.getbbox())
    image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    return image


def clip_mask(image, coordinates):
    points = [tuple(float(value) for value in point.split(":")) for point in coordinates.split()]
    points = [(round(x*(image.width-1)), round(y*(image.height-1))) for x, y in points]
    alpha = np.array(image.getchannel("A"))
    matte = np.zeros_like(alpha)
    cv2.fillPoly(matte, [np.asarray(points, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
    image.putalpha(Image.fromarray(np.minimum(alpha, matte)))
    return image.crop(image.getbbox())


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--camera", choices=CAMERAS)
    options = args.parse_args()
    refs = BATCH / "references"
    refs.mkdir(exist_ok=True)
    records = load_records()
    columns = ("heel_x", "heel_y", "toe_x", "toe_y", "half_width")
    for camera in (options.camera,) if options.camera else CAMERAS:
        if not any(all(record.get(f"{camera}_{col}") for col in columns) for record in records):
            continue
        photos = sorted(CAPTURE.glob(f"{camera}_*.jpg"))
        if len(photos) != 1:
            raise ValueError(f"Expected one raw photo for {camera}, found {len(photos)}.")
        source = np.array(Image.open(photos[0]).convert("RGB"))
        for record in records:
            values = [record.get(f"{camera}_{col}") for col in columns]
            if not all(values):
                continue
            name = f"{record['id']}-{camera}"
            image = shoe_mask(source, [int(value) for value in values])
            image.save(refs / f"{name}.png")
            if record.get(f"{camera}_clip"):
                image = clip_mask(image, record[f"{camera}_clip"])
                image.save(refs / f"{name}-masked.png")
            print(name, image.size, flush=True)
    columns = 5
    tile_width, tile_height = 230, 165
    items = [(r, p) for r in records for p in sorted(refs.glob(f"{r['id']}-*.png"))]
    sheet = Image.new("RGB", (columns * tile_width, tile_height * ((len(items)+columns-1)//columns)), "#e6ebee")
    draw = ImageDraw.Draw(sheet)
    for index, (record, path) in enumerate(items):
        image = Image.open(path).convert("RGBA")
        image.thumbnail((220, 131))
        x = index % columns * tile_width
        y = index // columns * tile_height
        sheet.paste(image, (x + (tile_width-image.width)//2, y + (139-image.height)//2), image)
        draw.text((x+5, y+143), f"{path.stem} {record['name']}", fill="#12232f")
    sheet.save(BATCH / "reference-crops.png")


if __name__ == "__main__":
    main()




