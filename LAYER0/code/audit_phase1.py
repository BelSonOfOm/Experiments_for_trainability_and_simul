"""audit_phase1.py — read-only audit of the merged phase-1 dataset (26 Nov 2026). Changes nothing it reads.

WHAT it checks, per problem of results/phase1 (rows/, arrays/, layer0/, manifest.csv), with the readings outputs:
  A  inventory: 608 rows, each with its arrays/ and layer0/ file, file name = dataset_run.fname(task_id), no duplicate
     task, manifest = 608 done + the 5 known missing, row done and all 11 steps "ok";
  B  COVARIANCE circuits are the per-term ones of 24 Nov (redo_24nov flag, every generator one term, ZZ_i_j or X_j,
     n mixer terms);
  C  internal consistency: no NaN or infinity anywhere in a row; N_train >= 2; depths below < at < above; behaviour has
     the three depths for every observable and finite final losses; commutant sum D d = 2^n;
  D  files: every .npz opens and its stored CRCs verify (zipfile.testzip reads every byte); layer-0 distance matrix
     N_train x N_train, symmetric, zero diagonal, finite, >= 0; connection indices inside [0, N_train); stored values
     finite; the C-weighted Zhou spectra finite;
  E  provenance: each file has the same members, sizes and CRCs as the copy named by manifest.csv (ppti_01/02/03);
  F  readings: one error-free line per problem in eda_phase1_full and readings_fix, whose type, n and dim g match the row;
  G  the 96 problems of seen_96.txt are all in the 608 (they are excluded from the held-out tests).
Usage (from LAYER0/code): python3 audit_phase1.py run K J   (part J of K, resumable; one JSON line per problem)
                          python3 audit_phase1.py summary
"""
from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PH = RES / "phase1"
OUT = RES / "audit_phase1"
STEPS = ["layer0", "classical", "toric", "markov", "circuit", "behaviour", "purities", "action_C", "commutant",
         "simulability", "connectome_presheaf"]
KNOWN_MISSING = {"TS-archive:LSST:n=6:class 62 vs rest", "TS-archive:LSST:n=6:class 65 vs rest",
                 "TS-archive:LSST:n=6:class 90 vs rest", "chem-generator:H4-chain:n=8:hf_weight",
                 "chem-generator:H4-rectangle:n=8:hf_weight"}


def fname(t: str) -> str:
    return t.replace(":", "_").replace(" ", "_").replace("/", "_")     # as dataset_run.fname


def nonfinite(x, path="") -> list:
    if isinstance(x, float):
        return [] if math.isfinite(x) else [path]
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in nonfinite(v, f"{path}.{k}")]
    if isinstance(x, list):
        return [p for i, v in enumerate(x) for p in nonfinite(v, f"{path}[{i}]")]
    return []


def crcs(p: Path) -> dict:
    with zipfile.ZipFile(p) as z:
        return {i.filename: (i.file_size, i.CRC) for i in z.infolist()}


def manifest() -> dict:
    return {r["task_id"]: r for r in csv.DictReader((PH / "manifest.csv").open())}


def one(task: str, src: str) -> dict:
    f = fname(task)
    bad = []
    rp, ap, lp = PH / "rows" / f"{f}.json", PH / "arrays" / f"{f}.npz", PH / "layer0" / f"{f}.npz"
    r = json.loads(rp.read_text())
    if r.get("task_id") != task:
        bad.append("A: task_id differs from file name")
    if r.get("done") is not True or any(r.get("status", {}).get(s) != "ok" for s in STEPS):
        bad.append("A: not done or a step not ok: " + str({s: r.get("status", {}).get(s) for s in STEPS if r.get("status", {}).get(s) != "ok"}))
    n, N = r["n"], r["N_train"]
    if r["type"] == "COVARIANCE":
        g = r.get("generators") or []
        names = [x.split("(")[0] for x in g]
        one_term = all(x.endswith("(1 terms)") for x in g)
        shapes = all((x.startswith("ZZ_") and len(x.split("_")) == 3) or (x.startswith("X_") and len(x.split("_")) == 2) for x in names)
        if not r.get("redo_24nov") or not one_term or not shapes or sum(x.startswith("X_") for x in names) != n:
            bad.append(f"B: not the per-term circuits (redo {bool(r.get('redo_24nov'))}, generators {g[:3]}...)")
    nf = nonfinite(r)
    if nf:
        bad.append(f"C: {len(nf)} non-finite values, e.g. {nf[:3]}")
    if N < 2:
        bad.append("C: N_train < 2")
    dp = r.get("depths") or {}
    if not (dp.get("below", 0) < dp.get("at", 0) < dp.get("above", 0)):
        bad.append(f"C: depths not increasing {dp}")
    beh = r.get("behaviour") or {}
    obs = {k.split("|")[0] for k in beh}
    missing = [f"{o}|{l}" for o in obs for l in ("below", "at", "above") if f"{o}|{l}" not in beh]
    if missing:
        bad.append(f"C: behaviour missing {missing[:3]}")
    losses = [run.get("final_loss") for v in beh.values() for run in v.get("runs", [])]
    if any(x is None or not math.isfinite(x) for x in losses):
        bad.append("C: a final loss is missing or not finite")
    if (r.get("commutant") or {}).get("sum_Dd") != 2 ** n:
        bad.append("C: commutant sum D d != 2^n")
    broken = set()
    for p in (ap, lp):
        if not p.exists():
            bad.append(f"A: {p.parent.name} file missing")
            continue
        try:
            with zipfile.ZipFile(p) as z:
                if z.testzip() is not None:
                    bad.append(f"D: {p.parent.name} CRC failure")
                    broken.add(p)
        except zipfile.BadZipFile:
            bad.append(f"D: {p.parent.name} not a valid npz")
            broken.add(p)
            continue
        s = RES / src / p.parent.name / p.name
        if not s.exists():
            bad.append(f"E: no {p.parent.name} copy in {src}")
        elif crcs(s) != crcs(p):
            bad.append(f"E: {p.parent.name} differs from the {src} copy")
    s = RES / src / "rows" / rp.name
    if not s.exists() or json.loads(s.read_text()) != r:
        bad.append(f"E: row differs from the {src} copy")
    if lp.exists() and lp not in broken:
        z = np.load(lp)
        D = z["D"]
        if D.shape != (N, N) or not np.all(np.isfinite(D)) or np.abs(D - D.T).max() > 1e-9 or np.abs(np.diag(D)).max() > 0 or D.min() < 0:
            bad.append(f"D: layer-0 distance matrix wrong (shape {D.shape}, N {N})")
        c = z["conns"]
        if c.size and (c.max() >= N or c[c >= 0].min() < 0):
            bad.append("D: a connection index outside [0, N_train)")
        if "values" in z.files and not np.all(np.isfinite(z["values"])):
            bad.append("D: non-finite layer-0 values")
    if ap.exists() and ap not in broken:
        z = np.load(ap, allow_pickle=True)
        for k in z.files:
            if k.startswith("zhou_") and not np.all(np.isfinite(np.asarray(z[k], dtype=float))):
                bad.append(f"D: non-finite {k}")
    return {"task": task, "type": r["type"], "n": n, "dim_g": r["dim_g"], "bad": bad}


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)["task"] for f in OUT.glob("audit_*.jsonl") for l in f.open() if l.strip()}
    man = manifest()
    tasks = sorted(t for t, m in man.items() if m["state"].startswith("done"))
    with (OUT / f"audit_{J}of{K}.jsonl").open("a") as f:
        for t in tasks[J::K]:
            if t in have:
                continue
            try:
                o = one(t, man[t]["source"])
            except Exception as e:  # noqa: BLE001
                o = {"task": t, "bad": [f"audit crashed: {e!r}"[:300]]}
            f.write(json.dumps(o) + "\n")
            f.flush()


def readings(rows: dict) -> list:
    bad = []
    for name, pat, keys in (("readings pass", "eda_phase1_full/checks_*.jsonl", ("error",)),
                            ("readings_fix", "readings_fix/fix_*.jsonl", ("error", "log_g_error", "zc_error"))):
        good = {}
        for f in sorted(RES.glob(pat)):
            for l in f.open():
                if l.strip():
                    o = json.loads(l)
                    if not any(k in o for k in keys):
                        good.setdefault(o["task"], []).append(o)
        miss = set(rows) - set(good)
        extra = set(good) - set(rows)
        if miss or extra:
            bad.append(f"F: {name}: {len(miss)} problems without a good line, {len(extra)} unknown")
        for t, L in good.items():
            if t in rows:
                o = L[-1]
                if o.get("type") != rows[t]["type"] or o.get("n") != rows[t]["n"] or ("dim_g" in o and o["dim_g"] != rows[t]["dim_g"]):
                    bad.append(f"F: {name}: {t} type, n or dim g differs from the row")
    return bad


def summary() -> None:
    L = {}
    for f in sorted(OUT.glob("audit_*.jsonl")):
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                L[o["task"]] = o
    man = manifest()
    done = {t for t, m in man.items() if m["state"].startswith("done")}
    missing = set(man) - done
    top = []
    if len(done) != 608 or missing != KNOWN_MISSING:
        top.append(f"A: manifest has {len(done)} done, missing {sorted(missing)}")
    files = {p.stem for p in (PH / "rows").glob("*.json")}
    if files != {fname(t) for t in done}:
        top.append(f"A: row files and manifest differ ({len(files ^ {fname(t) for t in done})} names)")
    if len({fname(t) for t in done}) != len(done):
        top.append("A: two tasks share a file name")
    seen = [l.strip() for l in (RES / "seen_96.txt").open() if l.strip()]
    if len(seen) != 96 or not set(seen) <= done:
        top.append(f"G: seen_96.txt has {len(seen)} lines, {len(set(seen) - done)} not in phase 1")
    top += readings(L)
    print(f"audited {len(L)} of {len(done)} problems")
    worst = [(t, o["bad"]) for t, o in L.items() if o["bad"]]
    print(f"problems with a finding: {len(worst)}")
    for t, b in worst[:20]:
        print("  ", t, b)
    print("dataset-level findings:", top if top else "none")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summary()
