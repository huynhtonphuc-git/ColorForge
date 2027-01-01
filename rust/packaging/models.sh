#!/usr/bin/env bash
# Fetches CineForge's two vision models, which are too large for git, into data/cineforge/vision and checks them. Run from rust/.
set -euo pipefail
d=data/cineforge/vision; mkdir -p "$d"
sum() { if command -v sha256sum > /dev/null; then sha256sum -c "$@"; else shasum -a 256 -c "$@"; fi; }
for f in depth.cfb embed.cfb; do
  [ -f "$d/$f" ] || { curl -fL --retry 5 --retry-all-errors -o "$d/$f.part" "https://github.com/huynhtonphuc-git/ColorForge/releases/download/models-1/$f" && mv "$d/$f.part" "$d/$f"; }
done
(cd "$d" && sum ../vision_sha256.txt)
