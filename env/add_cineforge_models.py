"""Add CineForge's two optional vision models: download them from Hugging Face, convert them to OpenVINO, delete the downloads.
Run by "Add CineForge models.bat" (needs transformers, which that file installs). The app itself needs neither torch's
model code nor transformers afterwards. Models only measure the scene; they never set pixel colours."""
import shutil, subprocess, sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]; MODELS = ROOT / "third_party" / "cineforge_vision" / "models"
JOBS = [("depth-anything/Depth-Anything-V2-Small-hf", "depth-anything-v2-small-hf", "depth-anything-v2-small", "depth.xml", "export_depth.py"),
        ("google/siglip2-base-patch16-224", "siglip2-base-patch16-224", "siglip2-base-vision", "vision.xml", "export_embedder.py")]
for repo, src, dst, xml, script in JOBS:
    if (MODELS / dst / xml).exists():
        print(f"{dst}: already there"); continue
    print(f"{repo}: downloading ...", flush=True)
    snapshot_download(repo, local_dir=str(MODELS / src), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"{dst}: converting ...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "env" / script), str(MODELS / src), str(MODELS / dst)], check=True)
    shutil.rmtree(MODELS / src, ignore_errors=True)
print("Done. Restart ColorForge; CineForge now shows the depth look and scene-matched film colours.")
