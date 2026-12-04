"""Generate independent Hunyuan shapes for the annotated rack capture."""
import argparse
import importlib.util
import os
from pathlib import Path

from PIL import Image
import torch

from prepare import BATCH, ROOT, load_records, reference

spec = importlib.util.spec_from_file_location("local_shape", ROOT / "work/generate-mini-footwear.py")
local_shape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_shape)

def sources(shoe, alternate, third=False):
    preferred = shoe.get("preferred_camera") or "gige1"
    if third:
        return ("gige3",)
    if alternate:
        return tuple(camera for camera in ("gige1", "gige2") if camera != preferred)
    return (preferred,)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Shoe IDs. The full rack is the default.")
    camera_options = parser.add_mutually_exclusive_group()
    camera_options.add_argument("--alternate", action="store_true")
    camera_options.add_argument("--third", action="store_true")
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    trials = BATCH / "candidates"
    trials.mkdir(exist_ok=True)
    pipeline = local_shape.SweepPipeline.from_pretrained(
        os.environ.get("SHOE_MODEL_DIR", str(ROOT / "work/model")),
        "hunyuan3d-dit-v2-mini-turbo", "fp16",
    )
    failures = []
    for shoe in load_records():
        key = shoe["id"]
        if args.only and key not in args.only:
            continue
        for camera in sources(shoe, args.alternate, args.third):
            source, angle = reference(shoe, camera)
            revision = "-masked" if source.stem.endswith("-masked") else ""
            out = trials / f"{key}-{camera}-s{args.seed}-r{args.grid}{revision}.glb"
            if out.exists():
                continue
            try:
                image = Image.open(source).convert("RGBA")
                if angle:
                    image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
                mesh = pipeline(
                    image=image, num_inference_steps=5, num_chunks=6500,
                    octree_resolution=args.grid, generator=torch.Generator().manual_seed(args.seed),
                    enable_pbar=False,
                )[0]
                if mesh is None or not len(mesh.faces):
                    raise ValueError("Hunyuan returned no triangles")
                temp = out.with_suffix(".tmp")
                temp.write_bytes(mesh.export(file_type="glb"))
                temp.replace(out)
                print(key, shoe["name"], camera, len(mesh.faces), flush=True)
            except Exception as error:
                failures.append((out.name, str(error)))
                print("Failed", out.name, repr(error), flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} generation failures. See the batch log.")


if __name__ == "__main__":
    main()



