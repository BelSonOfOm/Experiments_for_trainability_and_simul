"""make_floor_lists.py — lists for the floor of 22 Dec on the PPTI (fix_f64.py floor; LOG.md 22 Dec).
Every problem whose basis of g finished and whose floor is not yet in results/fix_f64, dealt over the given machines
by estimated cost (the readings pass's seconds, longest first, each to the least loaded machine), with the files each
machine needs (rows, arrays, problem folders), paths relative to DALAS/.
Usage (from LAYER0/code): python3 make_floor_lists.py 02 03 04 05"""
import glob
import json
import sqlite3
import sys
from pathlib import Path

import build_dataset as BD

HERE = Path(__file__).resolve().parent
LAYER0 = HERE.parent
DALAS = LAYER0.parent
machines = sys.argv[1:]
done = set()
for f in glob.glob(str(LAYER0 / "results" / "fix_f64" / "*.jsonl")):
    for l in open(f):
        o = json.loads(l)
        if "F_OLS_f64" in o:
            done.add(o["task"])
sec = {}
R_ = LAYER0 / "results"
for f in (glob.glob(str(R_ / "eda_phase1_full" / "checks_*.jsonl")) + glob.glob(str(R_ / "phase2_ppti0*" / "readings" / "eda" / "checks_*.jsonl"))
          + glob.glob(str(R_ / "phase2_ppti0*" / "audit_cov" / "readings" / "eda" / "checks_*.jsonl"))
          + glob.glob(str(R_ / "phase2_ppti0*" / "from01" / "audit_cov" / "readings" / "eda" / "checks_*.jsonl"))
          + glob.glob(str(R_ / "phase2_ppti0*" / "from01" / "readings" / "eda" / "checks_*.jsonl"))):
    for l in open(f):
        o = json.loads(l)
        if o.get("sec"):
            sec[o["task"]] = max(sec.get(o["task"], 0), o["sec"])
db = sqlite3.connect(DALAS / "COURSEWORK" / "TME4" / "data_final" / "harvest.sqlite")
pdir = dict(db.execute("SELECT task_id, problem_dir FROM task").fetchall())
items = []
for t, e in BD.target_rows().items():
    g = e.get("tgt")
    if g is None or not g.get("dim_g_finished") or (g.get("status") or {}).get("behaviour_vp") != "ok" or t in done:
        continue
    rel = Path(e["root"]).resolve().relative_to(LAYER0.resolve())
    items.append((sec.get(t, 600.0), t, str(rel)))
items.sort(reverse=True)
load = {m: 0.0 for m in machines}
out = {m: [] for m in machines}
for s, t, rel in items:
    m = min(load, key=load.get)
    load[m] += s
    out[m].append((t, rel))
D = HERE / "floor_lists"
D.mkdir(exist_ok=True)
for m in machines:
    with open(D / f"list_{m}.txt", "w") as f:
        f.writelines(f"{t}\t{rel}\n" for t, rel in out[m])
    files = set()
    for t, rel in out[m]:
        stem = BD.safe(t)
        files |= {f"LAYER0/{rel}/rows/{stem}.json", f"LAYER0/{rel}/arrays/{stem}.npz",
                  f"COURSEWORK/TME4/data_final/{pdir[t]}"}
    missing = [p for p in files if not (DALAS / p).exists()]
    assert not missing, missing[:5]
    with open(D / f"files_{m}.txt", "w") as f:
        f.writelines(p + "\n" for p in sorted(files))
    print(m, len(out[m]), "problems", round(load[m] / 3600, 1), "core-hours (readings-pass seconds)")
print("total", len(items), "problems;", len(done), "already have a floor")
