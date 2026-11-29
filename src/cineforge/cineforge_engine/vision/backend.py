"""Local vision model (llama.cpp server, CPU). It only answers questions about pictures.

Nothing here touches pixels of the grade: the model reads small copies and returns text. The
engine decides what to do with the answers, and every answer is validated against a fixed list.

Files live in <project>/third_party/cineforge_vision (git-ignored): llama/llama-server.exe and models/*.gguf.
"""
from __future__ import annotations

import atexit
import base64
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4] / "third_party" / "cineforge_vision"  # moved 2026-11-15
MODEL = "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
MMPROJ = "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"


class VisionModel:
    def __init__(self, port: int = 8097, threads: int = 8, root: Path = ROOT):
        self.url = f"http://127.0.0.1:{port}"
        exe = root / "llama" / "llama-server.exe"
        model, mmproj = root / "models" / MODEL, root / "models" / MMPROJ
        for f in (exe, model, mmproj):
            if not f.exists():
                raise FileNotFoundError(f"vision model file missing: {f}")
        self.log = open(root / "server.log", "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [str(exe), "-m", str(model), "--mmproj", str(mmproj), "--port", str(port), "--host", "127.0.0.1",
             "-t", str(threads), "-c", "8192", "--no-webui"],
            stdout=self.log, stderr=subprocess.STDOUT)
        atexit.register(self.stop)
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.proc.poll() is not None:
                raise RuntimeError("vision server exited; see vision/server.log")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        self.load_seconds = time.time() - t0
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.5)
        raise RuntimeError("vision server did not become ready in 180 s")

    def stop(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()
            self.log = None

    def ask(self, image_bgr8, prompt: str, max_tokens: int = 200) -> str:
        """One picture (8-bit BGR array), one question, text back. Temperature 0."""
        ok, buf = cv2.imencode(".jpg", image_bgr8, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("could not encode picture")
        body = {"temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
            {"type": "text", "text": prompt}]}]}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def ask_json(self, image_bgr8, prompt: str, max_tokens: int = 200) -> dict:
        """Like ask(), returning the first JSON object in the answer ({} if there is none)."""
        text = self.ask(image_bgr8, prompt, max_tokens)
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {}
        try:
            out = json.loads(m.group(0))
            return out if isinstance(out, dict) else {}
        except json.JSONDecodeError:
            return {}


def fit(img, long_side: int):
    h, w = img.shape[:2]
    k = long_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img


def labelled_row(images, labels, cell: int = 448, bar: int = 40):
    """Candidates side by side, each under a large letter, on one picture for the model."""
    tiles = []
    for im, lab in zip(images, labels):
        im = fit(im, cell)
        box = np.full((cell + bar, cell, 3), 0, np.uint8)
        y, x = bar + (cell - im.shape[0]) // 2, (cell - im.shape[1]) // 2
        box[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.putText(box, lab, (cell // 2 - 12, bar - 9), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(box)
        tiles.append(np.full((cell + bar, 8, 3), 60, np.uint8))
    return np.hstack(tiles[:-1])
