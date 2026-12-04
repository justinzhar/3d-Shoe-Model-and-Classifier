"""Shared CPU image embeddings for the rack models."""
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

FEATURE_MODEL = "ResNet18_Weights.IMAGENET1K_V1"


class ShoeEncoder:
    def __init__(self):
        torch.set_num_threads(3)
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.preprocess = weights.transforms()
        self.model = resnet18(weights=weights).eval()
        self.model.fc = torch.nn.Identity()

    def encode(self, paths, flip=False):
        tensors = []
        for path in paths:
            with Image.open(path) as source:
                shoe = ImageOps.exif_transpose(source).convert("RGBA")
            bounds = shoe.getbbox()
            if bounds is None:
                raise ValueError(f"No visible pixels in {Path(path).name}")
            shoe = shoe.crop(bounds)
            shoe.thumbnail((208, 208), Image.Resampling.LANCZOS)
            panel = Image.new("RGB", (224, 224), (205, 205, 205))
            panel.paste(shoe, ((224 - shoe.width) // 2, (224 - shoe.height) // 2), shoe)
            tensors.append(self.preprocess(panel))
            if flip:
                tensors.append(self.preprocess(ImageOps.mirror(panel)))
        with torch.inference_mode():
            return torch.nn.functional.normalize(self.model(torch.stack(tensors))).numpy()
