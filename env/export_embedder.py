"""Convert the SigLIP 2 image tower to OpenVINO once (needs torch + transformers; the app then needs neither).

  py env\export_embedder.py [vision/models/siglip2-base-patch16-224] [vision/models/siglip2-base-vision]

Source model: google/siglip2-base-patch16-224 (Apache-2.0). Measured 2026-11-14: the OpenVINO output
equals PyTorch's to 3e-6, and a cold start to the first embedding takes 1.6 s instead of about 25 s.
"""
import sys
from pathlib import Path

import openvino as ov
import torch
from transformers import SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "cineforge_vision" / "models"
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "siglip2-base-patch16-224"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "siglip2-base-vision"


class Tower(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(pixel_values=x).pooler_output


model = ov.convert_model(Tower(SiglipVisionModel.from_pretrained(str(src), dtype=torch.float32).eval()),
                         example_input=torch.zeros(2, 3, 224, 224))
model.reshape([-1, 3, 224, 224])
dst.mkdir(parents=True, exist_ok=True)
ov.save_model(model, str(dst / "vision.xml"), compress_to_fp16=False)
print("written", dst / "vision.xml")
