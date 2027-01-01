#!/usr/bin/env bash
# Opens the packed app as a user would, asks it a few questions, and takes a picture of the screen: smoke.sh <folder with the package> <folder for pictures>
set -euo pipefail
dist=$1; shots=$2; mkdir -p "$shots"; work=$(mktemp -d)
if [ "$(uname)" = Darwin ]; then
  hdiutil attach -quiet -nobrowse -mountpoint "$work/dmg" "$dist"/*.dmg; cp -R "$work/dmg/ColorForge.app" "$work/"; hdiutil detach -quiet "$work/dmg"
  prog="$work/ColorForge.app/Contents/MacOS/ColorForge"; file "$prog" | grep arm64
else
  7z x -bso0 -o"$work" "$dist"/*.zip; prog="$work/ColorForge/ColorForge.exe"
fi
"$prog" --port 8799 > "$shots/log.txt" 2>&1 & pid=$!
for _ in $(seq 60); do curl -sf http://127.0.0.1:8799/api/state > "$shots/state.json" && grep -q '"ready":true' "$shots/state.json" && break; sleep 1; done
grep -q '"ready":true' "$shots/state.json"; grep -q 'Kodachrome 64' "$shots/state.json"
# another module, asked of a second copy without a window: in the first, the open page would take its own module back
"$prog" --no-window --port 8798 > "$shots/log2.txt" 2>&1 & second=$!
for _ in $(seq 60); do curl -sf http://127.0.0.1:8798/api/state | grep -q '"ready":true' && break; sleep 1; done
curl -sf -H 'Content-Type: application/json' -d '{"id":"cineforge"}' http://127.0.0.1:8798/api/module
for _ in $(seq 60); do curl -sf http://127.0.0.1:8798/api/state > "$shots/cine.json" && grep -q '"module":"cineforge"' "$shots/cine.json" && break; sleep 1; done
[ "$(grep -o '"ok":true' "$shots/cine.json" | wc -l)" -eq 3 ]  # with both vision models
kill $second
sleep 8
if [ "$(uname)" = Darwin ]; then screencapture -x "$shots/screen.png" || true
else powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; \$s=[Windows.Forms.Screen]::PrimaryScreen.Bounds; \$b=New-Object Drawing.Bitmap \$s.Width,\$s.Height; [Drawing.Graphics]::FromImage(\$b).CopyFromScreen(0,0,0,0,\$b.Size); \$b.Save('$(cygpath -w "$shots")\\screen.png')" || true; fi
cat "$shots/log.txt"
kill -0 $pid  # still running with its window open
kill $pid
