"""Collects the licence of every library inside the Rust app: python rust/tools/licences.py (after a change in Cargo.lock). Writes rust/licences/."""
import collections, hashlib, json, subprocess
from pathlib import Path

RUST = Path(__file__).resolve().parents[1]; OUT = RUST / "licences"; OUT.mkdir(exist_ok=True); used = {}
for target in ("x86_64-pc-windows-msvc", "aarch64-apple-darwin"):
    m = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target], cwd=RUST, capture_output=True, check=True).stdout)
    pk = {p["id"]: p for p in m["packages"]}; nodes = {n["id"]: n for n in m["resolve"]["nodes"]}; todo = [i for i, p in pk.items() if p["name"] == "colorforge"]; seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i); todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]  # not build or test tools
    used.update({i: pk[i] for i in seen if pk[i]["source"]})
rows = sorted(used.values(), key=lambda p: (p["name"], p["version"])); texts = collections.OrderedDict(); bare = []
for p in rows:
    d = Path(p["manifest_path"]).parent; files = [f for f in sorted(d.iterdir()) if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE"))]
    if not files:
        bare.append(p["name"])
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip(); texts.setdefault(hashlib.sha1(" ".join(t.split()).encode()).hexdigest(), [t, []])[1].append(f"{p['name']} {p['version']}")
with open(OUT / "libraries.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("Libraries inside ColorForge 2.0 (Rust) and their licences. Source code of each: https://crates.io/crates/<name>\n\n")
    f.writelines(f"{p['name']} {p['version']}  {p['license'] or p['license_file']}  {p['repository'] or ''}\n" for p in rows)
    for t, who in texts.values():
        f.write("\n" + "=" * 100 + "\n" + ", ".join(who) + "\n" + "=" * 100 + "\n" + t + "\n")
print(len(rows), "libraries,", len(texts), "texts; without a licence file:", bare)
print(collections.Counter(p["license"] for p in rows).most_common())
