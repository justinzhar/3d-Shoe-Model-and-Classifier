"""Generate Hunyuan multiview alternatives from matched left and right camera crops."""
import argparse
import os

from PIL import Image
import torch

from generate import local_shape
from prepare import BATCH, ROOT, load_records, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", required=True)
    parser.add_argument("--pair", choices=("opposite", "adjacent"), default="opposite")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--grid", type=int, default=128)
    args = parser.parse_args()
    trials = BATCH / "candidates"
    trials.mkdir(exist_ok=True)
    pipe = local_shape.SweepPipeline.from_pretrained(
        os.environ.get("SHOE_MODEL_DIR", str(ROOT / "work/model")),
        "hunyuan3d-dit-v2-mv", "fp16",
    )
    failures = []
    for record in load_records():
        key = record["id"]
        if key not in args.only:
            continue
        out = trials / f"{key}-mv{args.pair}-s{args.seed}-r{args.grid}.glb"
        if out.exists():
            continue
        try:
            near, near_angle = reference(record, "gige1")
            far, far_angle = reference(record, "gige3")
            front = Image.open(near).convert("RGBA").rotate(
                near_angle, expand=True, resample=Image.Resampling.BICUBIC
            )
            back = Image.open(far).convert("RGBA").rotate(
                far_angle, expand=True, resample=Image.Resampling.BICUBIC
            )
            if args.pair == "opposite":
                images = {"front": front, "back": back.transpose(Image.Transpose.ROTATE_180)}
            else:
                images = {"front": front, "right": back}
            mesh = pipe(image=images, num_inference_steps=21, num_chunks=6500,
                        octree_resolution=args.grid, generator=torch.Generator().manual_seed(args.seed),
                        enable_pbar=False)[0]
            if mesh is None or not len(mesh.faces):
                raise ValueError("empty Hunyuan mesh")
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(mesh.export(file_type="glb"))
            tmp.replace(out)
            print(key, record["name"], args.pair, len(mesh.faces), flush=True)
        except Exception as error:
            failures.append(key)
            print(key, repr(error), flush=True)
    if failures:
        raise SystemExit(f"Failed shoes: {', '.join(failures)}")


if __name__ == "__main__":
    main()

