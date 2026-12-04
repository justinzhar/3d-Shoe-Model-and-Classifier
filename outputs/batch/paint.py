"""Paint geometry candidates and render their actual GLB materials from eight directions."""
import argparse
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image
import torch
import trimesh

from prepare import BATCH, ROOT, load_records, reference
from review import make_sheet

spec = importlib.util.spec_from_file_location("footwear_generator", ROOT / "outputs/generate-shoes.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def capture_references(shoe, candidate):
    camera = candidate.split("-")[1]
    if camera.startswith("mv"):
        camera = "gige1"
    auxiliary = "gige1" if camera == "gige2" else "gige2"
    return reference(shoe, camera), reference(shoe, auxiliary)


def paint(shoe, candidate, path, args):
    (first, angle), (second, second_angle) = capture_references(shoe, candidate)
    geometry = BATCH / "selected-geometry" / f"{candidate}.glb"
    script = ROOT / "work/paint-runtime/ai-paint-local.py"
    with TemporaryDirectory(prefix="painting-", dir=path.parent) as temporary:
        temp = Path(temporary) / "painted.glb"
        command = [sys.executable, "-u", str(script), str(geometry), str(first), str(temp),
                   "--angle", str(angle), "--standard", "--pixels", str(args.pixels),
                   "--steps", str(args.steps), "--four-views" if args.four_views else "--shoe-views"]
        if not args.one_photo and second.exists() and shoe.get("solo_paint") != "yes":
            command += ["--top-photo", str(second), "--top-angle", str(second_angle)]
        subprocess.run(command, check=True, cwd=ROOT)
        generator.require_embedded_texture(temp)
        final = temp
        sole = outsole_reference(shoe)
        if sole:
            projected = Path(temporary) / "observed-sole.glb"
            alignment = ROOT / "work/paint-runtime/photo_alignment.py"
            subprocess.run(
                [sys.executable, "-u", str(alignment), str(temp), str(first), str(second),
                 str(projected), "--sole", str(sole), "--sole-only", "--normalize-sole-exposure",
                 "--minimum-overlap", ".78", "--blend", ".88"],
                check=True, cwd=ROOT,
            )
            generator.require_embedded_texture(projected)
            final = projected
        final.replace(path)


def outsole_reference(shoe):
    override = shoe.get("outsole_reference")
    if override:
        path = ROOT / override
    elif shoe.get("outsole_camera"):
        path, _ = reference(shoe, shoe["outsole_camera"])
    else:
        return None
    return path if path.is_file() else None

def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--pixels", type=int, default=384)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--include-flagged", action="store_true")
    parser.add_argument("--one-photo", action="store_true")
    parser.add_argument("--four-views", action="store_true")
    args = parser.parse_args()
    root = BATCH / "textured-candidates"
    root.mkdir(exist_ok=True)
    review = BATCH / "review"
    with (review / "geometry.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    records = {row["id"]: row for row in load_records()}
    failures = []
    variant = f"{4 if args.four_views else 8}v-{1 if args.one_photo else 2}ref-{args.pixels}px-{args.steps}s"
    for row in rows:
        key = row["id"]
        if (args.only and key not in args.only) or not row["candidate"]:
            continue
        if row["flags"] and not args.include_flagged:
            continue
        suffix = "-solephoto" if outsole_reference(records[key]) else ""
        name = f"{row['candidate']}-{variant}{suffix}"
        path = root / f"{name}.glb"
        print("Painting", key, row["name"], name, flush=True)
        try:
            if not path.exists():
                paint(records[key], row["candidate"], path, args)
            mesh = trimesh.load(path, force="mesh", process=False)
            make_sheet(mesh).save(review / f"{name}.png")
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            failures.append(name)
            print(name, repr(error), flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} painting failures. See batch log.")


if __name__ == "__main__":
    main()




