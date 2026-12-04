"""Run Hunyuan3D-Paint Turbo with CPU rasterization and staged CUDA models."""
import argparse
import gc
import json
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import trimesh

from diffusers import AutoencoderKL, DDIMScheduler, EulerAncestralDiscreteScheduler, LCMScheduler, UNet2DConditionModel
from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel
from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig
from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap


def load_unet(folder):
    config = json.loads((folder / "config.json").read_text())
    with torch.device("meta"):
        unet = UNet2p5DConditionModel(UNet2DConditionModel.from_config(config))
    tensors = {}
    path = folder / "diffusion_pytorch_model.safetensors"
    with path.open("rb") as file:
        start = struct.unpack("<Q", file.read(8))[0]
        entries = json.loads(file.read(start))
        expected = set(unet.state_dict())
        actual = set(entries) - {"__metadata__"}
        unused_adapter = {key for key in actual if ".attn2.to_k_ip." in key or ".attn2.to_v_ip." in key or key.startswith("unet.image_proj_model.")}
        if expected - actual or actual - expected - unused_adapter:
            raise ValueError(f"Checkpoint mismatch. Missing {sorted(expected-actual)[:8]}, extra {sorted(actual-expected)[:8]}")
        for key in expected:
            spec = entries[key]
            lo, hi = spec["data_offsets"]
            dtype = {"F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16}[spec["dtype"]]
            file.seek(start + 8 + lo)
            data = bytearray(hi - lo)
            if file.readinto(data) != len(data):
                raise EOFError(key)
            tensors[key] = torch.frombuffer(data, dtype=dtype).reshape(spec["shape"]).to(torch.float16)
    unet.load_state_dict(tensors, strict=True, assign=True)
    return unet.eval()


class StagedPaint(HunyuanPaintPipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda")

    def encode_images(self, images):
        return torch.cat([super(StagedPaint, self).encode_images(part) for part in images.split(1, dim=1)], dim=1)

    def denoise(self, *args, **kwargs):
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        print("Generating Hunyuan texture views...", flush=True)
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                return super().denoise(*args, **kwargs)
        finally:
            self.unet.unet.to("cpu")
            self.unet.unet_dual.to("cpu")
            torch.cuda.empty_cache()
            self.vae.to("cuda")


def paint_engine(model_dir, turbo, adapter, references):
    image_embeds = None
    if adapter:
        from paint_image_condition import image_prompt
        print("Encoding reference photos for the Paint image prompt...", flush=True)
        image_embeds = image_prompt(model_dir, references)
        gc.collect()
    print("Loading Paint UNet into CPU memory...", flush=True)
    unet = load_unet(model_dir / "unet")
    if adapter:
        from paint_image_condition import attach_image_prompt
        attach_image_prompt(unet.unet, model_dir, adapter)
    print("Loading Paint VAE...", flush=True)
    vae = AutoencoderKL.from_pretrained(
        model_dir / "vae", torch_dtype=torch.float16, local_files_only=True, use_safetensors=False
    ).eval()
    scheduler = DDIMScheduler.from_pretrained(model_dir / "scheduler", local_files_only=True)
    pipe = StagedPaint(vae=vae, text_encoder=None, tokenizer=None, unet=unet,
                       scheduler=scheduler, feature_extractor=None)
    scheduler_type = LCMScheduler if turbo else EulerAncestralDiscreteScheduler
    pipe.scheduler = scheduler_type.from_config(scheduler.config, timestep_spacing="trailing")
    pipe.set_turbo(turbo)
    pipe.enable_vae_slicing()
    def load_reference(module, _):
        module.to("cuda")

    def load_denoiser(module, inputs, kwargs):
        if next(unet.unet_dual.parameters()).is_cuda:
            unet.unet_dual.to("cpu")
            torch.cuda.empty_cache()
        module.to("cuda")
        if adapter:
            added = dict(kwargs.get("added_cond_kwargs") or {})
            embeddings = image_embeds.to(device=inputs[0].device, dtype=inputs[0].dtype)
            added["image_embeds"] = [embeddings.expand(inputs[0].shape[0], -1, -1)]
            kwargs["added_cond_kwargs"] = added
        return inputs, kwargs

    unet.unet_dual.register_forward_pre_hook(load_reference)
    unet.unet.register_forward_pre_hook(load_denoiser, with_kwargs=True)
    unet.unet.learned_text_clip_ref = torch.nn.Parameter(
        unet.unet.learned_text_clip_ref.detach().to("cuda"), requires_grad=False
    )
    unet.unet.learned_text_clip_gen = torch.nn.Parameter(
        unet.unet.learned_text_clip_gen.detach().to("cuda"), requires_grad=False
    )
    pipe.vae.to("cuda")
    return pipe, image_embeds


def save_controls(renderer, config, directory):
    maps = []
    for index, (elev, azim) in enumerate(zip(config.candidate_camera_elevs, config.candidate_camera_azims)):
        normal = renderer.render_normal(elev, azim, use_abs_coor=True, return_type="pl")
        position = renderer.render_position(elev, azim, return_type="pl")
        normal.save(directory / f"normal-{index}.png")
        maps.append((normal, position))
    return tuple([image.resize((pixels,pixels), Image.Resampling.LANCZOS) for image in kind]
                 for kind in zip(*maps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--angle", type=float, default=20)
    parser.add_argument("--pixels", type=int, default=384)
    parser.add_argument("--adapter",type=float,default=0.)
    parser.add_argument("--standard", action="store_true")
    parser.add_argument("--steps", type=int, default=24)
    view_options = parser.add_mutually_exclusive_group()
    view_options.add_argument("--four-views", action="store_true")
    view_options.add_argument("--shoe-views", action="store_true")
    parser.add_argument("--top-photo", type=Path, help="Optional second image reference.")
    parser.add_argument('--top-angle', type=float, default=-44)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument("--views-dir",type=Path,help="Bake previously generated Paint views.")
    parser.add_argument("--atlas-size", type=int, default=1024, choices=(1024,2048))
    parser.add_argument("--reuse-uv", action="store_true",
                        help="Use the input GLB's existing UV layout for another Paint run.")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    if args.standard and args.adapter:
        parser.error("--adapter requires Paint Turbo")
    global pixels
    pixels = args.pixels
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    log = args.output.with_suffix("")
    log.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(args.mesh, force="mesh")
    subfolder = "hunyuan3d-paint-v2-0" + ("" if args.standard else "-turbo")
    model_dir = Path(os.environ.get("SHOE_PAINT_MODEL_DIR", "work/paint-model")) / subfolder
    config = Hunyuan3DTexGenConfig("", str(model_dir), model_dir.name)
    config.render_size = 768
    config.texture_size = args.atlas_size
    config.candidate_view_weights = [1, .35, .7, .35, .55, .08]
    if args.four_views:
        config.candidate_camera_azims = [0, 180, 0, 180]
        config.candidate_camera_elevs = [0, 0, 90, -90]
        config.candidate_view_weights = [1, .8, .85, .12]
    if args.shoe_views:
        config.candidate_camera_azims = [0, 180, 90, 270, 30, 210, 0, 180]
        config.candidate_camera_elevs = [0, 0, 0, 0, 20, 20, 90, -90]
        config.candidate_view_weights = [1, 1, .6, .6, .55, .55, 1.05, .55]
    renderer = MeshRender(default_resolution=config.render_size, texture_size=config.texture_size, device="cpu")
    if args.reuse_uv:
        if getattr(mesh.visual, "uv", None) is None:
            parser.error("--reuse-uv requires a mesh with UV coordinates.")
        renderer.load_mesh(mesh)
    else:
        renderer.load_mesh(mesh_uv_wrap(mesh))
    painter = object.__new__(Hunyuan3DPaintPipeline)
    painter.config = config
    painter.render = renderer
    if args.views_dir:
        views = [Image.open(args.views_dir / f"ai-view-{i}.png").convert("RGB")
                 for i in range(len(config.candidate_camera_azims))]
    else:
        print("Rendering normals and positions on CPU...", flush=True)
        normals, positions = save_controls(renderer, config, log)
        if args.controls_only:
            return

        image = Image.open(args.photo).convert("RGBA").rotate(args.angle, expand=True, resample=Image.Resampling.BICUBIC)
        reference = painter.recenter_image(image).resize((pixels,pixels), Image.Resampling.LANCZOS)
        reference.save(log / "reference.png")
        references = [reference]
        if args.top_photo:
            top = Image.open(args.top_photo).convert("RGBA").rotate(args.top_angle, expand=True, resample=Image.Resampling.BICUBIC)
            top = painter.recenter_image(top).resize((pixels,pixels), Image.Resampling.LANCZOS)
            top.save(log / "reference-top.png")
            references.append(top)
        pipe, image_embeds = paint_engine(model_dir, turbo=not args.standard,
                                          adapter=args.adapter,references=references)
        texture_options = {"guidance_scale": 1.0} if args.adapter else {}
        camera_info = [(((azim // 30) + 9) % 12) // {-20:1,0:1,20:1,-90:3,90:3}[elev]
                        + {-20:0,0:12,20:24,-90:36,90:40}[elev]
                        for azim, elev in zip(config.candidate_camera_azims, config.candidate_camera_elevs)]
        views = pipe(references, width=pixels, height=pixels, num_inference_steps=args.steps,
                     num_in_batch=len(camera_info),
                     camera_info_ref=[list(range(len(references)))], camera_info_gen=[camera_info],
                     normal_imgs=[normals], position_imgs=[positions],
                     generator=torch.Generator("cuda").manual_seed(args.seed), **texture_options).images
        for index, view in enumerate(views):
            view.save(log / f"ai-view-{index}.png")
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    print("Baking the AI-generated views into the mesh UV atlas...", flush=True)
    generated = [view.resize((config.render_size, config.render_size), Image.Resampling.LANCZOS) for view in views]
    texture, mask = painter.bake_from_multiview(generated, config.candidate_camera_elevs,
                                              config.candidate_camera_azims,
                                              config.candidate_view_weights, method="fast")
    from hy3dgen.texgen.differentiable_renderer import mesh_render
    from paint_cpu_inpaint import mesh_vertex_inpaint
    mesh_render.meshVerticeInpaint = mesh_vertex_inpaint
    texture = painter.texture_inpaint(texture, (mask.squeeze(-1).numpy()*255).astype(np.uint8))
    renderer.set_texture(texture)
    final = renderer.save_mesh()
    final.export(args.output)
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()














