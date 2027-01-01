"""Names the addresses of a CF_SAMPLE file: python hot.py <samples> <cf-bench.exe> [lap name part] [rows]. Needs addr2line and a build with line tables."""
import re
import subprocess
import sys
from collections import defaultdict

path, exe = sys.argv[1:3]
want, rows = (sys.argv[3] if len(sys.argv) > 3 else ""), int(sys.argv[4]) if len(sys.argv) > 4 else 22
laps, hits, far = {}, defaultdict(dict), {}
for line in open(path):
    w = line.rstrip("\n").split(" ", 3)
    if w[0] == "lap":
        laps[int(w[1])] = (w[3], float(w[2]))
    elif w[0] == "name":
        far[int(w[1])] = "library: " + " ".join(w[2:])
    elif int(w[0]) in laps:
        hits[int(w[0])][int(w[1])] = float(w[2])
addr = sorted({a for h in hits.values() for a in h if 0 <= a < 1 << 30})
base = 0x140000000
out = subprocess.run(["addr2line", "-a", "-i", "-f", "-C", "-e", exe], input="\n".join(hex(a + base) for a in addr), text=True, capture_output=True).stdout
name, cur = {}, None
for block in re.split(r"^(?=0x[0-9a-f]+$)", out, flags=re.M)[1:]:
    w = block.split("\n")
    at = [l.split(" (")[0].replace("\\", "/") for l in w[2::2]]
    own = [re.sub(r".*crates/", "", l) for l in at if "crates/" in l and "/registry/" not in l]
    lib = [re.sub(r".*(registry/src/[^/]*|library)/", "", l) for l in at]
    name[int(w[0], 16) - base] = own[0] if own else (lib[0] + " " + w[1][:60] if lib else "?")
for i, (lap, sec) in sorted(laps.items()):
    if want not in lap or i not in hits:
        continue
    total, by = sum(hits[i].values()), defaultdict(float)
    for a, n in hits[i].items():
        by["idle or Windows" if a == -1 else name.get(a, far.get(a, "other library"))] += n
    print(f"{lap}  {sec:.2f} s")
    for k, n in sorted(by.items(), key=lambda t: -t[1])[:rows]:
        print(f"  {n / total * sec:6.2f} s  {k}")
