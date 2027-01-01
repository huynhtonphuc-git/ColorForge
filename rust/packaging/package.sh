#!/usr/bin/env bash
# Packs the finished program with its film data: packaging/package.sh <folder with the program> <output folder>. Run from rust/.
set -euo pipefail
bin=$1; out=$2; root=..
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
mkdir -p "$out"; work=$(mktemp -d)
papers() { cp "$root/LICENSE" "$1/LICENSE.txt"; cp NOTICE.md "$1/NOTICE.md"; cp -R licences "$1/licences"; }
if [ "$(uname)" = Darwin ]; then
  app="$work/ColorForge.app"; res="$app/Contents/Resources"
  mkdir -p "$app/Contents/MacOS" "$res" "$work/ColorForge.iconset"
  cp "$bin/ColorForge" "$app/Contents/MacOS/"; cp -R data "$res/data"; papers "$res"
  sed "s/__VERSION__/${version%%-*}/" packaging/macos/Info.plist > "$app/Contents/Info.plist"
  for s in 16 32 128 256; do sips -z $s $s "$root/assets/icon_256.png" --out "$work/ColorForge.iconset/icon_${s}x${s}.png" > /dev/null; done
  iconutil -c icns "$work/ColorForge.iconset" -o "$res/ColorForge.icns"; rm -r "$work/ColorForge.iconset"
  # no paid Apple certificate: signed for this computer only, so macOS asks before the first start
  codesign --force --sign - "$app"; codesign --verify --strict "$app"
  ln -s /Applications "$work/Applications"
  hdiutil create -quiet -volname ColorForge -srcfolder "$work" -ov -format UDZO "$out/ColorForge-$version-macos-arm64.dmg"
else
  app="$work/ColorForge"; mkdir -p "$app"
  cp "$bin/ColorForge.exe" "$app/"; cp -R data "$app/data"; papers "$app"
  (cd "$work" && 7z a -bso0 ColorForge.zip ColorForge); mv "$work/ColorForge.zip" "$out/ColorForge-$version-windows-x64.zip"
fi
rm -r "$work"; ls -l "$out"
