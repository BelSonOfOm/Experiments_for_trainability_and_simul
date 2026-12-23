"""make_f64_lists.py — the problems fix_f64 has not done yet, for the PPTI (22 Dec; LOG.md 22 Dec).
Each problem goes to the machine that holds its row (results/phase2_pptiNN/X on the laptop is results/phase2/X there);
n >= 9 to that machine's card (gpu_NN.txt), n <= 8 to its CPU parts (cpu_NN.txt). Lines: task<TAB>root relative to LAYER0.
Usage (from LAYER0/code): python3 make_f64_lists.py"""
import glob
import json
import re
from pathlib import Path

import build_dataset as BD

HERE = Path(__file__).resolve().parent
LAYER0 = HERE.parent
done = set()
for f in glob.glob(str(LAYER0 / "results" / "fix_f64" / "**" / "fix_*.jsonl"), recursive=True):
    for l in open(f):
        o = json.loads(l)
        if "error" not in o:
            done.add(o["task"])
D = HERE / "f64_lists"
D.mkdir(exist_ok=True)
out = {}
for t, e in sorted(BD.target_rows().items()):
    g = e.get("tgt")
    if g is None or (g.get("status") or {}).get("behaviour_vp") != "ok" or t in done:
        continue
    rel = str(Path(e["root"]).resolve().relative_to(LAYER0.resolve()))
    m = re.match(r"results/phase2_ppti(\d\d)(/.*)?$", rel)
    assert m, rel
    mach, sub = m.group(1), m.group(2) or ""
    kind = "gpu" if g["n"] >= 9 else "cpu"
    out.setdefault((kind, mach), []).append(f"{t}\tresults/phase2{sub}\n")
for f in D.glob("*.txt"):
    f.unlink()
for (kind, mach), lines in sorted(out.items()):
    (D / f"{kind}_{mach}.txt").write_text("".join(lines))
    print(kind, mach, len(lines))
print("total", sum(len(v) for v in out.values()), "; already done", len(done))
