"""toric_run.py — the toric readings delta_2 and kappa_2 of layer 0, exactly, by toric_enum.evaluate_blocks.

Run (from LAYER0/code):
  python3 toric_run.py check                 known-answer checks (must all pass before any run)
  python3 toric_run.py run STEM [STEM ...]   for results/phase1/layer0/STEM.npz: writes results/toric_enum/STEM.json
Threads: NUMBA_NUM_THREADS (set it to the cores you may use).
Readings (READINGS_LOCKED.md): P = m(m+1)/2 pairs of connections, F footprints, Q = P - F,
delta_2 = 1 - F/P = Q/P, kappa_2 = (-S1 + S2 - S3)/F = (-Q - X)/F (the identity checked 159/159, toric_patterns_check.py).
"""
from __future__ import annotations

import itertools
import os
import json
import sys
import time
from pathlib import Path

import numpy as np

import toric_enum as te
import toric_patterns_check as pc

HERE = Path(__file__).resolve().parent
L0 = Path(os.environ["DALAS_TORIC_L0"]) if os.environ.get("DALAS_TORIC_L0") else HERE.parent / "results" / "phase1" / "layer0"   # 12 Dec: phase II
OUT = Path(os.environ["DALAS_TORIC_OUT"]) if os.environ.get("DALAS_TORIC_OUT") else HERE.parent / "results" / "toric_enum"


def readings(conns: np.ndarray, N: int) -> dict:
    m = len(conns)
    t0 = time.time()
    r = te.evaluate_blocks(conns, N)
    P = m * (m + 1) // 2
    F, X = r["F"], r["X"]
    Q = P - F
    return {"N": N, "m": m, "P": P, "F": F, "Q": Q, "X": X, "delta_2": Q / P if P else None,
            "kappa_2": (-Q - X) / F if F else None, "seconds": round(time.time() - t0, 1), "blocks": r["blocks"]}


def pair_reference(conns: np.ndarray, N: int) -> tuple:
    uk, kb = pc.fibre_table(conns, N)
    sl = pc.decode(uk, N)
    nsl = (sl < N).sum(1)
    A = np.zeros((N, N), np.int64)
    e = conns[conns[:, 2] < 0]
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1
    chi, _ = pc.euler_part(sl[nsl == 6], A)
    return len(uk), chi


def witness_layer(D: np.ndarray, r: float) -> np.ndarray:
    W = D <= r
    N = len(D)
    e = [(a, b) for a, b in itertools.combinations(range(N), 2) if np.any(W[:, a] & W[:, b])]
    t = [(a, b, c) for a, b, c in itertools.combinations(range(N), 3) if np.any(W[:, a] & W[:, b] & W[:, c])]
    C = np.full((len(e) + len(t), 3), -1, np.int64)
    if e:
        C[:len(e), :2] = e
    if t:
        C[len(e):] = t
    return C


def checks() -> bool:
    res = []
    # 1. the 4-cycle of eda_phase1.py: delta_2 = 0.1, kappa_2 = -1/9
    c4 = np.array([[0, 1, -1], [1, 2, -1], [2, 3, -1], [0, 3, -1]], np.int64)
    r = readings(c4, 4)
    res.append(("4-cycle: delta_2 = 0.1, kappa_2 = -1/9",
                abs(r["delta_2"] - 0.1) < 1e-12 and abs(r["kappa_2"] + 1 / 9) < 1e-12))
    # 2. witness-built layers (blocks, complete and partial) against the pair method
    rng = np.random.default_rng(0)
    for trial in range(4):
        N = 26
        pts = rng.random((4, 2))[rng.integers(0, 4, N)] + 0.15 * rng.random((N, 2))
        D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
        C = witness_layer(D, float(np.quantile(D, [0.08, 0.15, 0.3, 0.5][trial])))
        r = te.evaluate_blocks(C, N)
        F, X = pair_reference(C, N)
        res.append((f"witness layer {trial} ({len(r['blocks'])} blocks): F and X equal the pair method",
                    r["F"] == F and r["X"] == X))
    for name, ok in res:
        print(("PASS " if ok else "FAIL ") + name, flush=True)
    return all(ok for _, ok in res)


def main() -> None:
    if sys.argv[1] == "check":
        sys.exit(0 if checks() else 1)
    if sys.argv[1] == "run":
        if not checks():
            sys.exit("known-answer checks failed: nothing run")
        OUT.mkdir(parents=True, exist_ok=True)
        stems = sys.argv[2:]
        if len(stems) == 2 and stems[0] == "--list":                 # 7 Dec: a file with one stem per line
            stems = [x for x in Path(stems[1]).read_text().split() if x]
        for stem in stems:
            if (OUT / f"{stem}.json").exists():                          # done in an earlier run: kept
                continue
            z = np.load(L0 / f"{stem}.npz")
            r = readings(np.asarray(z["conns"], np.int64), int(z["N"]))
            r["task_file"] = stem
            (OUT / f"{stem}.json").write_text(json.dumps(r, indent=1))
            print(stem, "delta_2 %.9f kappa_2 %.9f" % (r["delta_2"], r["kappa_2"]), "seconds", r["seconds"], flush=True)


if __name__ == "__main__":
    main()
