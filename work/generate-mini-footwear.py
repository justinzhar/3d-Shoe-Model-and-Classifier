import importlib.util
from pathlib import Path
import json
from PIL import Image
import torch
from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from torch.nn.attention import sdpa_kernel, SDPBackend
from run_windows import StreamedPipeline

spec = importlib.util.spec_from_file_location("generator", "outputs/generate-shoes.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)

class SweepPipeline(StreamedPipeline):
    def __call__(self, *args, **kwargs):
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                return Hunyuan3DDiTFlowMatchingPipeline.__call__(self, *args, **kwargs)
        finally:
            self.release("model")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate footwear geometry with Hunyuan3D Mini Turbo.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--angle", type=float, default=20)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--grid", type=int, default=224)
    parser.add_argument('--expand', action='store_true')
    args = parser.parse_args()
    image = Image.open(args.photo).convert("RGBA").rotate(
        args.angle, expand=args.expand, resample=Image.Resampling.BICUBIC
    )
    pipe = SweepPipeline.from_pretrained("work/model", "hunyuan3d-dit-v2-mini-turbo", "fp16")
    mesh = pipe(image=image, num_inference_steps=5, num_chunks=6500, octree_resolution=args.grid,
                generator=torch.Generator().manual_seed(args.seed), enable_pbar=False)[0]
    fill = generator.mesh_checks(mesh)
    print(f"Geometry volume check passed, box fill {fill:.1%}.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

