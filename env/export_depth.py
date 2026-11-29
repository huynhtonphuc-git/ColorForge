"""Convert Depth Anything V2 Small to OpenVINO once (needs torch + transformers; the app needs neither).

  py env\export_depth.py [vision/models/depth-anything-v2-small-hf] [vision/models/depth-anything-v2-small]

Source model: depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0). Fixed 518 x 518 input.
"""
import sys
from pathlib import Path

import openvino as ov
import torch
from transformers import AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "cineforge_vision" / "models"
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "depth-anything-v2-small-hf"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "depth-anything-v2-small"


class Net(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(pixel_values=x).predicted_depth


model = ov.convert_model(Net(AutoModelForDepthEstimation.from_pretrained(str(src), dtype=torch.float32).eval()),
                         example_input=torch.zeros(1, 3, 518, 518))
model.reshape([1, 3, 518, 518])
dst.mkdir(parents=True, exist_ok=True)
ov.save_model(model, str(dst / "depth.xml"), compress_to_fp16=False)
print("written", dst / "depth.xml")
