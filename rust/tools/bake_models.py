"""The PMRID denoiser's published weights (Apache-2.0, github.com/megvii-research/PMRID) as the container the Rust app reads.
Usage: env/cf/python.exe rust/tools/bake_models.py"""
# half precision, as OpenVINO stores it for the Python app
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).parent))
import cfb

w = torch.load(ROOT / "third_party/PMRID/models/torch_pretrained.ckp", map_location="cpu", weights_only=True)
cfb.write(ROOT / "rust/data/models/pmrid.cfb", {k: v.numpy().astype("float16").astype("float32") for k, v in w.items()}, dict(source="PMRID, ECCV 2020, Megvii", licence="Apache-2.0")); print(len(w), "arrays")
