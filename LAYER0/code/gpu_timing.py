"""gpu_timing.py — measured GPU cost of the phase II steps that run on the card, for a few phase II problems (2 Dec 2026).

WHAT THIS FILE DOES. Step 3 of the validation in the approved GPU plan (LAYER0/LOG.md, 2 Dec): for each problem given,
the three GPU steps of dataset_run.py are timed with the phase II settings (RESTARTS, STEPS, STARTS, PRESHEAF_DRAWS of
dataset_run.py) on a sample of their work, and scaled to the whole:
  behaviour   every observable x RESTARTS restarts of one depth in one batch (as dataset_run with DALAS_GPU=1):
              the restarts of one observable timed for a few Adam steps after one warm-up, scaled linearly to every
              observable and to STEPS + 2 evaluations; each depth separately;
  variance    STARTS random starts per observable and depth: a sample of starts timed, scaled to STARTS;
  presheaf    random-angle draws at each depth: a few draws timed, scaled to PRESHEAF_DRAWS, plus the trained kernels
              (one draw per observable and depth).
The depths are the ones the CPU projection of 19-20 Nov used (results/timing/timing.csv, step depth_qfim), so the
GPU hours compare with that file's projected core-hours on the same circuits. Exception: COVARIANCE now has one
generator per term (24 Nov), so its depths are recomputed from the same QFIM rank with the new number of generators
(pipeline.depths_from_rank), and its CPU projection (old circuits) does not compare.
Output: results/gpu_timing/<host>.csv, one line per problem and step, and a summary line per problem.

Run, from LAYER0/code, in the venv, on a PPTI machine:
      python gpu_timing.py TASK [TASK ...]
"""
from __future__ import annotations

import ast
import csv
import math
import re
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                                    # noqa: E402
import gpu_circuit as G                                                 # noqa: E402
import dataset_run as DR                                                # noqa: E402

TIMING = HERE.parent / "results" / "timing" / "timing.csv"
OUT = HERE.parent / "results" / "gpu_timing"
SAMPLE_STEPS = 1       # Adam steps timed per depth (after one warm-up): 3 evaluations of the sample
SAMPLE_RUNS = 5        # runs in the timed sample (one observable's restarts), scaled to all observables x restarts
SAMPLE_STARTS = 5     # variance starts timed per observable and depth
SAMPLE_DRAWS = 2       # presheaf draws timed per depth


def cpu_rows(task: str) -> dict:
    return {r["step"]: r for r in csv.DictReader(open(TIMING)) if r["task_id"] == task}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_problem(task: str, w) -> None:
    host = socket.gethostname()
    d = P.load_problem(task)
    n = d["n"]
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    st_tr, st_te = P.encode(d, tr), P.encode(d, te)
    y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    k = circ.k
    cpu = cpu_rows(task)
    note = cpu.get("depth_qfim", {}).get("note", "")
    m = re.search(r"depths (\{.*?\})", note)
    if not m:
        print(f"{task}: no depths in timing.csv, skipped")
        return
    dep = ast.literal_eval(m.group(1))
    how = "timing.csv"
    if d["type"] == "COVARIANCE":
        R = max(int(x) for x in re.search(r"ranks \[([^\]]*)\]", note).group(1).split(","))
        dep = P.depths_from_rank(R, k)
        how = f"rank {R} of timing.csv, k = {k} per-term generators"
    t0 = time.time()
    try:
        tc = G.TCircuit(circ)
    except G.NoGPUForm as e:
        print(f"{task}: no GPU form ({e})")
        return
    t_build = time.time() - t0
    obs = P.observables(k)
    n_obs = len(obs)
    base = {"task_id": task, "type": d["type"], "n": n, "N_train": len(tr), "k": k, "host": host,
            "depths": f"{dep['below']}/{dep['at']}/{dep['above']}", "depths_from": how}
    total = t_build
    w.writerow({**base, "step": "build", "measured_s": round(t_build, 2), "projected_gpu_h": round(t_build / 3600, 4)})

    for di, lab in enumerate(("below", "at", "above")):
        L = dep[lab]
        cf = [(wv, np.random.default_rng([oi, di, rs, 0])) for oi, wv in enumerate(obs.values())
              for rs in range(DR.RESTARTS)]
        G.train_batch(tc, st_tr, y_tr, st_te, y_te, L, cf[:1], 1)              # warm-up (kernels, allocator)
        sample = cf[:SAMPLE_RUNS]
        sync()
        t0 = time.time()
        G.train_batch(tc, st_tr, y_tr, st_te, y_te, L, sample, SAMPLE_STEPS)    # SAMPLE_STEPS + 2 evaluations
        sync()
        per_eval = (time.time() - t0) / (SAMPLE_STEPS + 2)
        proj = per_eval * (len(cf) / len(sample)) * (DR.STEPS + 2)
        total += proj
        w.writerow({**base, "step": f"behaviour_{lab}", "measured_s": round(per_eval, 3), "projected_gpu_h": round(proj / 3600, 4),
                    "note": f"L={L}, {len(sample)} of {len(cf)} runs timed in one batch, scaled linearly (any gain from "
                            f"batching more runs is ignored: an upper bound)"})
        sync()
        t0 = time.time()
        G.variance_batch(tc, st_tr, y_tr, L, None, np.random.default_rng([0, di, 99]), SAMPLE_STARTS)
        sync()
        per_start = (time.time() - t0) / SAMPLE_STARTS
        proj = per_start * DR.STARTS * n_obs
        total += proj
        w.writerow({**base, "step": f"variance_{lab}", "measured_s": round(per_start, 4), "projected_gpu_h": round(proj / 3600, 4),
                    "note": f"seconds per start, x {DR.STARTS} starts x {n_obs} observables"})
        rng = np.random.default_rng(7)
        draws = [rng.uniform(0, 2 * math.pi, size=(L, k)) for _ in range(SAMPLE_DRAWS)]
        sync()
        t0 = time.time()
        G.presheaf_mean(tc, st_tr, d, draws)
        sync()
        per_draw = (time.time() - t0) / SAMPLE_DRAWS
        proj = per_draw * (DR.PRESHEAF_DRAWS + n_obs)
        total += proj
        w.writerow({**base, "step": f"presheaf_{lab}", "measured_s": round(per_draw, 3), "projected_gpu_h": round(proj / 3600, 4),
                    "note": f"seconds per draw, x ({DR.PRESHEAF_DRAWS} draws + {n_obs} trained kernels)"})
    cpu_h = sum(float(cpu[s]["projected_core_h"]) for s in ("train_eval", "presheaf") if s in cpu)
    w.writerow({**base, "step": "TOTAL_GPU_STEPS", "projected_gpu_h": round(total / 3600, 3),
                "note": f"CPU projection of the same steps (19-20 Nov, {'old circuits, ' if d['type'] == 'COVARIANCE' else ''}"
                        f"2 restarts in phase I's settings): {cpu_h:.0f} core-hours"})
    print(f"{task}: n={n} N={len(tr)} k={k} depths {base['depths']}: GPU steps projected {total / 3600:.1f} GPU-hours "
          f"(CPU projection of the same steps: {cpu_h:.0f} core-hours)", flush=True)
    del tc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    tasks = sys.argv[1:]
    if not tasks:
        print(__doc__)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{socket.gethostname()}.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "type", "n", "N_train", "k", "host", "depths", "depths_from", "step",
                                          "measured_s", "projected_gpu_h", "note"])
        if new:
            w.writeheader()
        for t in tasks:
            try:
                time_problem(t, w)
            except Exception as e:                                       # recorded, the next problem goes on
                print(f"{t}: ERROR {type(e).__name__}: {e}", flush=True)
                w.writerow({"task_id": t, "step": "ERROR", "note": f"{type(e).__name__}: {e}"})
            f.flush()


if __name__ == "__main__":
    main()
