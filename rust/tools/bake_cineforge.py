"""CineForge's data as the files the Rust app reads: numbers from film frames and trained weights, no picture, no film title, no frame name.
With --models also the two vision models (Depth Anything V2 Small, SigLIP 2 base; Apache-2.0) at half precision, which are too large for git.
Usage: env/cf/python.exe rust/tools/bake_cineforge.py [--models]"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).parent))
import cfb

SRC = ROOT / "src/cineforge/data"; OUT = ROOT / "rust/data/cineforge"; VISION = ROOT / "third_party/cineforge_vision/models"
half = lambda a: np.asarray(a).astype(np.float16)


def library():
    z = np.load(SRC / "looks/filmlib.npz"); classes = sorted(set(map(str, z["cls"]))); m = np.load(SRC / "models/prior_model.npz"); c = np.load(SRC / "models/cine_critic.npz")
    cfb.write(OUT / "library.cfb", dict(emb=half(z["emb"]), roles=z["roles"], film=z["film"], look=z["look"], cls=np.array([classes.index(str(v)) for v in z["cls"]], np.uint8)), dict(classes=classes))
    cfb.write(OUT / "critic.cfb", dict(**{"prior_" + k: m[k] for k in ("W", "b", "bank_emb", "bank_y", "class_medians", "global_median", "p05", "p95", "reliability")}, w_emb=c["w_emb"], w_craft=c["w_craft"], scale=c["scalar_scale"]),
              dict(targets=list(map(str, m["target_cols"])), tonal=list(map(str, m["tonal_classes"])), blend_ridge=float(m["blend_ridge"]), knn_k=int(m["knn_k"]), knn_tau=float(m["knn_tau"]), w_cinema=float(c["w_cinema"]), emb_scale=float(c["emb_scale"])))
    looks = [{k: v for k, v in l.items() if k != "seen_in"} for l in json.loads((SRC / "looks/film_looks.json").read_text("utf-8"))]
    (OUT / "looks.json").write_text(json.dumps(looks, indent=1), "utf-8", newline="\n")


def const(v):
    """The array behind an input, or None. Reshapes of a constant count as constant."""
    n = v.get_node()
    while n.get_type_name() in ("Convert", "Reshape", "Unsqueeze") and n.input_value(0).get_node().get_type_name() in ("Constant", "Convert"):
        n = n.input_value(0).get_node()
    return np.asarray(n.data) if n.get_type_name() == "Constant" and n.get_output_element_type(0).is_real() else None


def follow(o, name):
    """The step after o that belongs to the layer `name`; a step shared by two layers feeds both."""
    to = [t.get_node() for t in o.output(0).get_target_inputs()]
    return next((n for n in to if f"{name}/" in n.get_friendly_name()), to[0])


def weights(xml):
    """Each layer's weight, bias and gain by its PyTorch name."""
    import openvino as ov
    out = {}
    for o in ov.Core().read_model(str(xml)).get_ordered_ops():
        kind = o.get_type_name(); name = re.sub(r"^__module\.m\.|/.*", "", o.get_friendly_name())
        if kind in ("MatMul", "Convolution", "ConvolutionBackpropData", "MVN"):
            w = None if kind == "MVN" else const(o.input_value(1))
            if kind != "MVN" and w is None: continue
            if kind == "MatMul" and name == "head.attention": name = "head.attention.out_proj"
            if name + ".b" in out: continue          # one layer used several times
            if w is not None: out[name + ".w"] = w
            n = follow(o, name)
            while n.get_type_name() in ("Multiply", "Add") and (c := const(n.input_value(1))) is not None:
                out[name + (".g" if n.get_type_name() == "Multiply" else ".b")] = c.reshape(-1); n = follow(n, name)
                if name + ".b" in out: break
        elif kind in ("Broadcast", "Tile") and (c := const(o.input_value(0))) is not None and c.size > 1: out["token"] = c.reshape(-1)
        elif kind == "Interpolate" and (c := const(o.input_value(0))) is not None: out["position"] = c.reshape(c.shape[1], -1).T
        elif kind == "Concat" and "position_class" not in out and (c := const(o.input_value(0))) is not None and c.ndim == 3: out["position_class"] = c.reshape(-1)
        elif kind == "VariadicSplit" and (c := const(o.input_value(0))) is not None:
            for k, part in zip("qkv", np.split(c, 3)): out[f"head.attention.{k}_proj." + ("w" if c.ndim == 2 else "b")] = part
        elif kind == "Add" and name == "embeddings" and (c := const(o.input_value(1))) is not None and c.ndim == 3: out["position"] = c[0]
    return out


def models():
    for src, dst, credit in (("depth-anything-v2-small/depth.xml", "depth", "Depth Anything V2 Small, Yang et al. 2024, github.com/DepthAnything/Depth-Anything-V2"), ("siglip2-base-vision/vision.xml", "embed", "SigLIP 2 base patch16-224, image tower, Google 2025, huggingface.co/google/siglip2-base-patch16-224")):
        w = weights(VISION / src); f = OUT / f"vision/{dst}.cfb"; cfb.write(f, {k: half(v) for k, v in w.items()}, dict(source=credit, licence="Apache-2.0", changed="stored at half precision in another file format")); print(f.name, len(w), "arrays", f.stat().st_size >> 20, "MB", sum(v.size for v in w.values()))


library()
if "--models" in sys.argv: models()
