"""Assemble one individually named GLB and a review record per rack position."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import shutil

from PIL import Image, ImageDraw
import torch
import trimesh

from prepare import BATCH, ROOT, load_records
from review import make_sheet

spec = importlib.util.spec_from_file_location("rack_glb_validation", ROOT / "outputs/generate-shoes.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(items, output):
    columns = 5
    tile_width, tile_height = 260, 171
    sheet = Image.new("RGB", (columns * tile_width, tile_height * ((len(items)+columns-1)//columns)), "#eceff2")
    draw = ImageDraw.Draw(sheet)
    for i, item in enumerate(items):
        x, y = i % columns * tile_width, i // columns * tile_height
        path = BATCH / item["review"] if item["review"] else None
        if path and path.exists():
            thumb = Image.open(path).convert("RGB")
            w, h = thumb.size
            thumb = thumb.crop((w//2, h//2, 3*w//4, h-20))
            thumb.thumbnail((245, 133))
            sheet.paste(thumb, (x+(tile_width-thumb.width)//2, y), thumb if thumb.mode == "RGBA" else None)
        draw.text((x+8, y+134), f"{item['id']}  {item['name']}", fill="#1a232d")
        label = "Textured preview" if item["texture"] else "Geometry only" if item["file"] else "No model"
        draw.text((x+8, y+150), label, fill="#384956")
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="8v-2ref-384px-20s")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    selection = {r["id"]: r for r in read_csv(BATCH / "review/geometry.csv")}
    output = BATCH / "models"
    output.mkdir(exist_ok=True)
    review_status = BATCH / "review/visual.csv"
    decisions = {r["id"]: r for r in read_csv(review_status)} if review_status.exists() else {}
    index = BATCH / "inventory.csv"
    previous = {r["id"]: r for r in read_csv(index)} if index.exists() else {}
    records = []
    for shoe in load_records():
        key = shoe["id"]
        chosen = selection.get(key, {})
        candidate = chosen.get("candidate", "")
        record = dict(id=key, name=shoe["name"], file="", texture="", review="", flags=chosen.get("flags", ""),
                      visual_status="pending_visual_review", notes="", source_candidate="", sha256="")
        if candidate:
            paths = sorted((BATCH / "textured-candidates").glob(f"{candidate}-{args.variant}*.glb"))
            textured = bool(paths)
            source = paths[-1] if textured else BATCH / "selected-geometry" / f"{candidate}.glb"
            if textured:
                generator.require_embedded_texture(source)
            hashed = hashlib.sha256(source.read_bytes()).hexdigest()
            dst = output / f"{key}-{shoe['name']}.glb"
            current = hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else ""
            if current and current != hashed and not args.overwrite:
                if previous.get(key, {}).get("sha256") != current:
                    raise FileExistsError(f"{dst} was edited outside this exporter. To replace it, pass --overwrite.")
            if current != hashed:
                temp = dst.with_suffix(".tmp")
                shutil.copyfile(source, temp)
                temp.replace(dst)
            preview = BATCH / "review" / f"{key}-model.png"
            rendered = BATCH / "review" / (f"{source.stem}.png" if textured else f"{key}-geometry.png")
            if rendered.is_file():
                shutil.copyfile(rendered, preview)
            else:
                make_sheet(trimesh.load(source, force="mesh", process=False)).save(preview)
            record.update(file=str(dst.relative_to(BATCH)), texture="embedded" if textured else "",
                          review=str(preview.relative_to(BATCH)), source_candidate=source.name, sha256=hashed)
        decision = decisions.get(key, {})
        if record["flags"]:
            record["visual_status"] = "geometry_warning"
        if decision and decision.get("source_candidate") == record["source_candidate"]:
            record.update(visual_status=decision["status"], notes=decision["notes"])
        records.append(record)
        print(key, record["file"], record["texture"], record["flags"], flush=True)
    temporary_index = index.with_suffix(".tmp")
    write_csv(temporary_index, records)
    temporary_index.replace(index)
    contact_sheet(records, BATCH / "model-overview.png")


if __name__ == "__main__":
    main()


