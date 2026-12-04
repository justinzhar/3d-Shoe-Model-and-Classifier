"""Stream the verified Hunyuan3D checkpoint in three CUDA stages on Windows."""
import json
import runpy
import struct
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import yaml
from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config


class StreamedPipeline(Hunyuan3DDiTFlowMatchingPipeline):
    @classmethod
    def from_pretrained(cls, model_path, subfolder, variant):
        folder = Path(model_path) / subfolder
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        with torch.device("meta"):
            placeholders = {
                name: instantiate_from_config(config[name])
                for name in ("model", "vae", "conditioner")
            }
        pipeline = cls(
            **placeholders,
            scheduler=instantiate_from_config(config["scheduler"]),
            image_processor=instantiate_from_config(config["image_processor"]),
            device="meta",
            dtype=torch.float16,
        )
        pipeline.device = torch.device("cuda")
        pipeline.placeholders = placeholders
        pipeline.config = config
        pipeline.checkpoint = folder / f"model.{variant}.safetensors"
        return pipeline

    def load_stage(self, name):
        print(f"Loading {name} onto CUDA...", flush=True)
        # The VAE needs its initialized, nonpersistent Fourier frequencies.
        with torch.device("cuda" if name == "vae" else "meta"):
            component = instantiate_from_config(self.config[name])
        if name == "vae":
            component.half()
        with self.checkpoint.open("rb") as weights:
            header_size = struct.unpack("<Q", weights.read(8))[0]
            entries = json.loads(weights.read(header_size))
            state = {}
            for key, entry in entries.items():
                if not key.startswith(name + "."):
                    continue
                lo, hi = entry["data_offsets"]
                if entry["dtype"] != "F16":
                    raise ValueError(f"Unexpected checkpoint dtype for {key}")
                weights.seek(8 + header_size + lo)
                payload = bytearray(hi - lo)
                if weights.readinto(payload) != len(payload):
                    raise EOFError(f"Truncated checkpoint tensor {key}")
                tensor = torch.frombuffer(payload, dtype=torch.float16)
                state[key[len(name) + 1:]] = tensor.reshape(entry["shape"]).to("cuda")
        component.load_state_dict(state, strict=name != "vae", assign=True)
        if any(t.is_meta for t in component.parameters()) or any(t.is_meta for t in component.buffers()):
            raise RuntimeError(f"{name} still has unmaterialized tensors")
        return component.eval()

    def release(self, name):
        setattr(self, name, self.placeholders[name])
        torch.cuda.empty_cache()

    def encode_cond(self, *args, **kwargs):
        self.conditioner = self.load_stage("conditioner")
        try:
            print("Encoding camera views...", flush=True)
            conditioning = super().encode_cond(*args, **kwargs)
        finally:
            self.release("conditioner")
        self.model = self.load_stage("model")
        return conditioning

    def _export(self, *args, **kwargs):
        self.release("model")
        extractor = self.vae.surface_extractor
        self.vae = self.load_stage("vae")
        self.vae.surface_extractor = extractor
        try:
            print("Extracting mesh...", flush=True)
            return super()._export(*args, **kwargs)
        finally:
            self.release("vae")

    def __call__(self, *args, **kwargs):
        kwargs.update(num_inference_steps=28, num_chunks=4000, octree_resolution=192)
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                return super().__call__(*args, **kwargs)
        finally:
            self.release("model")


import hy3dgen.shapegen
torch.set_num_threads(4)
hy3dgen.shapegen.Hunyuan3DDiTFlowMatchingPipeline = StreamedPipeline
if __name__ == "__main__":
    runpy.run_path("outputs/generate-shoes.py", run_name="__main__")





