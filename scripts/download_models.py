"""Fetch the exact checkpoint revisions used by the shoe pipeline."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "shape": (
        "tencent/Hunyuan3D-2mini",
        "f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6",
        "model",
        "hunyuan3d-dit-v2-mini-turbo",
        ("config.yaml", "model.fp16.safetensors"),
    ),
    "multiview": (
        "tencent/Hunyuan3D-2mv",
        "3a761b539b29fe4ff64714813aa9560fd66f5de0",
        "model",
        "hunyuan3d-dit-v2-mv",
        ("config.yaml", "model.fp16.safetensors"),
    ),
    "paint": (
        "tencent/Hunyuan3D-2",
        "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
        "paint-model",
        "hunyuan3d-paint-v2-0",
        (
            "scheduler/scheduler_config.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.bin",
        ),
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*MODELS, "all"])
    args = parser.parse_args()
    groups = MODELS if args.group == "all" else [args.group]
    for group in groups:
        model, revision, folder, subfolder, files = MODELS[group]
        for filename in files:
            print(f"Downloading {model}/{subfolder}/{filename}", flush=True)
            hf_hub_download(
                repo_id=model,
                revision=revision,
                filename=f"{subfolder}/{filename}",
                local_dir=ROOT / "work" / folder,
            )


if __name__ == "__main__":
    main()
