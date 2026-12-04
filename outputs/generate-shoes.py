"""Generate one Hunyuan3D-2mv GLB per shoe in an annotated capture."""
import argparse
import base64
import io
import struct
import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROLES = ("front", "left", "back", "right")


def read_batch(path, allow_single_view=False):
    batch = json.loads(path.read_text(encoding="utf-8-sig"))
    if batch.get("version") != 1 or not batch.get("shoes"):
        raise ValueError("Expected a nonempty version-1 footwear batch.")
    seen = set()
    for shoe in batch["shoes"]:
        name = shoe["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name) or name in seen:
            raise ValueError(f"Invalid or duplicate shoe ID: {name!r}")
        if re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", name):
            raise ValueError(f"Reserved filename: {name!r}")
        seen.add(name)
        views = shoe["views"]
        sources = [views[role]["source"] for role in ROLES if role in views]
        min_views = 1 if allow_single_view else 2
        if "front" not in views or len(set(sources)) < min_views or len(set(sources)) != len(sources):
            raise ValueError(f"{name}: provide a front image and at least {min_views} distinct camera view(s) total.")
    return batch["shoes"]


def read_images(shoe):
    from PIL import Image

    images = {}
    for role in ROLES:
        if role not in shoe["views"]:
            continue
        payload = shoe["views"][role]["png"]
        with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as source:
            if source.format != "PNG" or source.mode != "RGBA":
                raise ValueError(f"{role}: expected a transparent PNG.")
            alpha = source.getchannel("A")
            if alpha.getextrema() != (0, 255):
                raise ValueError(f"{role}: expected both foreground and transparent background.")
            images[role] = source.copy()
    return images


def mesh_checks(mesh):
    import numpy as np
    import trimesh

    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Hunyuan returned an empty mesh.")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh contains nonfinite coordinates.")
    if not mesh.is_volume:
        raise ValueError("Mesh does not enclose a consistent volume.")
    _, dimensions = trimesh.bounds.oriented_bounds(mesh, angle_digits=0)
    box_volume = float(np.prod(dimensions))
    fill = float(mesh.volume) / box_volume if box_volume > 0 else 0
    if fill < 0.12:
        raise ValueError(f"Mesh fills only {fill:.1%} of its oriented box. Likely a collapsed surface.")
    return fill


def require_embedded_texture(path):
    with path.open("rb") as file:
        magic, version, _, size, chunk = struct.unpack("<4sIII4s", file.read(20))
        if magic != b"glTF" or version != 2 or chunk != b"JSON":
            raise ValueError("Expected a glTF 2 GLB.")
        model = json.loads(file.read(size))
    for material in model.get("materials", []):
        base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if base is not None:
            texture = model["textures"][base["index"]]
            image = model["images"][texture["source"]]
            if "bufferView" in image:
                return
    raise ValueError("Paint output has no embedded base-color texture.")


def write_mesh(mesh, destination, textured=False):
    with NamedTemporaryFile(dir=destination.parent, suffix=".glb", delete=False) as file:
        temporary = Path(file.name)
    try:
        mesh.export(str(temporary), file_type="glb")
        if textured:
            require_embedded_texture(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, default=Path("shoe-models"))
    parser.add_argument("--allow-single-view", action="store_true", help="Permit a single image as a preview when the other angles are unsuitable.")
    parser.add_argument("--only", help="Run one shoe ID as a smoke test.")
    parser.add_argument("--validate", action="store_true", help="Check inputs without loading Hunyuan.")
    parser.add_argument("--model-path", default="tencent/Hunyuan3D-2mv", help="Hugging Face model ID or absolute path to a local model directory.")
    parser.add_argument("--paint", action="store_true", help="Generate and embed an AI texture with Hunyuan3D-Paint.")
    parser.add_argument("--paint-model-path", default="tencent/Hunyuan3D-2", help="Paint model repository or local directory.")
    parser.add_argument("--paint-cpu-offload", action="store_true", help="Offload Paint components using Accelerate.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing GLBs.")
    args = parser.parse_args()
    if args.paint_cpu_offload and not args.paint:
        parser.error("--paint-cpu-offload requires --paint")
    try:
        shoes = read_batch(args.batch, allow_single_view=args.allow_single_view)
        if args.only:
            shoes = [shoe for shoe in shoes if shoe["id"] == args.only]
            if not shoes:
                raise ValueError(f"Unknown shoe ID: {args.only}")
        for shoe in shoes:
            read_images(shoe)
        if args.validate:
            print(f"Validated view images for {len(shoes)} shoe(s).")
            return 0
        suffix = "-ai-textured.glb" if args.paint else ".glb"
        jobs = [(shoe, args.out / (shoe["id"] + suffix)) for shoe in shoes]
        jobs = [(shoe, path) for shoe, path in jobs if args.overwrite or not path.exists()]
        if not jobs:
            print("All selected GLBs already exist.")
            return 0

        import torch
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment.")
        if args.paint:
            try:
                import custom_rasterizer
                import custom_rasterizer_kernel
                from hy3dgen.texgen import Hunyuan3DPaintPipeline
                if args.paint_cpu_offload:
                    import accelerate
            except ImportError as error:
                raise RuntimeError(f"Install the official Hunyuan3D-Paint dependencies and renderer extensions: {error}") from error
        args.out.mkdir(parents=True, exist_ok=True)
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            args.model_path, subfolder="hunyuan3d-dit-v2-mv", variant="fp16"
        )
    except Exception as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1

    failures = []
    paint_jobs = []
    for shoe, destination in jobs:
        try:
            print(f"Generating {shoe['id']}...", flush=True)
            images = read_images(shoe)
            mesh = pipeline(
                image=images,
                num_inference_steps=50,
                octree_resolution=256,
                num_chunks=8000,
                generator=torch.manual_seed(12345),
                output_type="trimesh",
            )[0]
            fill = mesh_checks(mesh)
            print(f"Geometry checks passed (box fill {fill:.1%}).", flush=True)
            if args.paint:
                paint_jobs.append((shoe["id"], destination, mesh, images["front"]))
            else:
                write_mesh(mesh, destination)
                print(f"Saved {destination}", flush=True)
        except Exception as error:
            failures.append(shoe["id"])
            print(f"{shoe['id']}: {error}", file=sys.stderr)
            torch.cuda.empty_cache()
    if paint_jobs:
        del pipeline
        torch.cuda.empty_cache()
        try:
            painter = Hunyuan3DPaintPipeline.from_pretrained(args.paint_model_path)
            if args.paint_cpu_offload:
                painter.enable_model_cpu_offload()
        except Exception as error:
            print(f"Paint setup failed: {error}", file=sys.stderr)
            return 1

        for shoe_id, destination, mesh, reference in paint_jobs:
            try:
                print(f"Generating AI texture for {shoe_id}...", flush=True)
                painted = painter(mesh, image=reference)
                write_mesh(painted, destination, textured=True)
                print(f"Saved {destination}", flush=True)
            except Exception as error:
                failures.append(shoe_id)
                print(f"{shoe_id}: {error}", file=sys.stderr)
                torch.cuda.empty_cache()
    if failures:
        print("Failed: " + ", ".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())




