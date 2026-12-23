"""gpu_validate.py — phase-I problems retrained on the GPU and compared with their phase-I CPU rows (GPU plan, 2 Dec 2026).

WHAT THIS FILE DOES. Step 2 of the validation in the approved GPU plan (LAYER0/LOG.md, 2 Dec): a few phase-I problems
are run again through dataset_run.py with DALAS_GPU=1, redoing only the two steps that move to the GPU (behaviour and
connectome_presheaf; every other step is copied from the phase-I row), and the results are compared with phase I.
The seeds are those of phase I, so restarts 0 and 1 (phase I ran 2), the variance runs and the presheaf draws start
from exactly the same angles; the GPU runs 5 restarts (2 Dec decision), restarts 2 to 4 are new and not compared.
The gap to the best restart is not compared either: with 5 restarts the best is taken over more runs.

Run, from LAYER0/code, with the phase-I folder LAYER0/results/phase1 present (rows, arrays, layer0, manifest.csv):
      python3 gpu_validate.py choose              the problems (one per type at the largest phase-I size, plus
                                                  QUANTUM and DIAGONAL at n = 6), written to results/gpu_validate/tasks.txt
      python3 gpu_validate.py prepare             copies their phase-I files into results/gpu_validate
      DALAS_GPU=1 python3 gpu_validate.py run     the two steps on the GPU (complex64; DALAS_GPU_DOUBLE=1 for complex128)
      python3 gpu_validate.py compare             the differences, one line per problem and quantity; table in
                                                  results/gpu_validate/compare.csv
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
P1 = HERE.parent / "results" / "phase1"
OUTV = HERE.parent / "results" / "gpu_validate"
STEPS_REDONE = ("behaviour", "connectome_presheaf")
KEYS_REDONE = ("behaviour", "gluing", "readings_skipped", "done", "total_seconds", "behaviour_device")
ARRAY_PREFIXES = ("curve_", "angles_", "w_", "kernel_", "zhou_")       # written by the two redone steps


def safe(task: str) -> str:
    return task.replace(":", "_").replace(" ", "_").replace("/", "_")


def choose() -> list:
    rows = {}
    for r in csv.DictReader(open(P1 / "manifest.csv")):
        if r["state"].startswith("done"):
            row = json.loads((P1 / "rows" / f"{safe(r['task_id'])}.json").read_text())
            rows[r["task_id"]] = (r["type"], int(r["n"]), int(row.get("N_train", 0)))
    picks = []

    def median_pick(typ, n):
        c = sorted((N, t) for t, (ty, nn, N) in rows.items() if ty == typ and nn == n)
        return c[len(c) // 2][1] if c else None
    for typ in ("QUANTUM", "DIAGONAL", "GRAPH", "COVARIANCE"):
        nmax = max(nn for ty, nn, _ in rows.values() if ty == typ)
        picks.append(median_pick(typ, nmax))
    for typ in ("QUANTUM", "DIAGONAL"):
        t = median_pick(typ, 6)
        if t and t not in picks:
            picks.append(t)
    picks = [t for t in picks if t]
    OUTV.mkdir(parents=True, exist_ok=True)
    (OUTV / "tasks.txt").write_text("\n".join(picks) + "\n")
    for t in picks:
        print(f"{rows[t][0]:11s} n={rows[t][1]:2d} N_train={rows[t][2]:4d}  {t}")
    return picks


def tasks() -> list:
    return [t for t in (OUTV / "tasks.txt").read_text().splitlines() if t]


def prepare() -> None:
    for sub in ("rows", "arrays", "layer0"):
        (OUTV / sub).mkdir(parents=True, exist_ok=True)
    for t in tasks():
        s = safe(t)
        row = json.loads((P1 / "rows" / f"{s}.json").read_text())
        for st in STEPS_REDONE:
            row["status"].pop(st, None)
            row.get("seconds", {}).pop(st, None)
        for k in KEYS_REDONE:
            row.pop(k, None)
        (OUTV / "rows" / f"{s}.json").write_text(json.dumps(row, indent=0))
        z = np.load(P1 / "arrays" / f"{s}.npz", allow_pickle=True)
        np.savez_compressed(OUTV / "arrays" / f"{s}.npz",
                            **{k: z[k] for k in z.files if not k.startswith(ARRAY_PREFIXES)})
        shutil.copy2(P1 / "layer0" / f"{s}.npz", OUTV / "layer0" / f"{s}.npz")
        print(f"prepared {t}")


def run() -> None:
    import os
    if os.environ.get("DALAS_GPU") != "1":
        sys.exit("set DALAS_GPU=1")
    import dataset_run as DR
    DR.OUT = OUTV
    for t in tasks():
        t0 = time.time()
        DR.run_one(t)
        row = json.loads((OUTV / "rows" / f"{safe(t)}.json").read_text())
        print(f"{t}: {row.get('behaviour_device')}  behaviour {row['seconds'].get('behaviour')} s "
              f"(phase I CPU: {phase1_seconds(t, 'behaviour')} s), presheaf {row['seconds'].get('connectome_presheaf')} s "
              f"(phase I CPU: {phase1_seconds(t, 'connectome_presheaf')} s), status "
              f"{row['status'].get('behaviour')}/{row['status'].get('connectome_presheaf')}, wall {time.time() - t0:.0f} s")


def phase1_seconds(t, step):
    f = P1 / "rows" / f"{safe(t)}.json"                 # absent on the PPTI (phase I lives on the laptop): "?"
    return json.loads(f.read_text()).get("seconds", {}).get(step) if f.exists() else "?"


def compare() -> None:
    out = []
    for t in tasks():
        s = safe(t)
        a = json.loads((P1 / "rows" / f"{s}.json").read_text())
        b = json.loads((OUTV / "rows" / f"{s}.json").read_text())
        if b.get("status", {}).get("behaviour") != "ok":
            print(f"{t[:60]:60s} not run yet")
            continue
        za = np.load(P1 / "arrays" / f"{s}.npz", allow_pickle=True)
        zb = np.load(OUTV / "arrays" / f"{s}.npz", allow_pickle=True)
        worst = {}

        def upd(name, x, y):
            if x is None or y is None:
                return
            dlt = abs(float(x) - float(y))
            if not np.isfinite(dlt):
                dlt = 0.0 if (np.isnan(float(x)) and np.isnan(float(y))) else float("inf")
            worst[name] = max(worst.get(name, 0.0), dlt)
        for key, ra in a["behaviour"].items():
            rb = b["behaviour"][key]
            for i, run_a in enumerate(ra["runs"]):
                run_b = rb["runs"][i]
                for q in ("final_loss", "test_loss", "train_acc", "test_acc"):
                    upd(q, run_a.get(q), run_b.get(q))
            for q in ("var_grad_first", "mean_var_f"):
                upd(q, ra[q], rb[q])
        for key, ga in a.get("gluing", {}).items():
            gb = b.get("gluing", {}).get(key)
            if gb:
                upd("alignment", ga["alignment"], gb["alignment"])
                upd("mantel_r", ga["mantel_r"], gb["mantel_r"])
        for k in za.files:
            if k.startswith(("curve_", "kernel_", "zhou_")) and k in zb.files and za[k].shape == zb[k].shape:
                name = k.split("_")[0] + " arrays"
                worst[name] = max(worst.get(name, 0.0), float(np.max(np.abs(za[k].astype(float) - zb[k].astype(float)))))
        for q, v in sorted(worst.items()):
            out.append({"task": t, "quantity": q, "max_abs_difference": v})
            print(f"{t[:60]:60s} {q:16s} {v:.2e}")
    with open(OUTV / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "quantity", "max_abs_difference"])
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"choose": choose, "prepare": prepare, "run": run, "compare": compare}.get(cmd, lambda: print(__doc__))()
