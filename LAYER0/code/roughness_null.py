"""roughness_null.py — the label roughness on layer 0 read against random labels (READINGS_LOCKED.md, 26 Nov 2026).

WHAT: for each problem of the merged phase 1, R(y) = ỹᵀΔỹ / ỹᵀỹ exactly as eda_phase1.roughness computes it (Δ the Zhou
Laplacian of layer 0's connections with unit weights, inputs with at least one connection, ỹ the centred training labels),
then z = (R(y) − E_π R) / sd_π R over permutations π of those labels: E_π R = tr(CΔC) / (N − 1) exactly (C = I − 11ᵀ/N),
sd_π from M = 1000 random permutations (seed 0). One JSON line per problem in results/roughness_null/.
HOW: Δ is built from the layer-0 file's integer array of connections (−1 padding) by np.bincount, the same sums as
eda_phase1.zhou_lowmem without Python lists, so the largest layer 0 (198 million connections) fits on a PPTI node.
Usage (from LAYER0/code):  python3 roughness_null.py checks      known answers
                           python3 roughness_null.py run K J     part J of K (resumable)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ["DALAS_EDA_PHASE1"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eda_phase1 as E   # noqa: E402  (find, fname, done_tasks, zhou_lowmem, roughness: the pass's own definitions)
import pipeline as P     # noqa: E402

OUT = (Path(os.environ["DALAS_READINGS_ROOT"]) / "readings" / "roughness_null") if os.environ.get("DALAS_READINGS_ROOT") \
    else HERE.parent / "results" / "roughness_null"     # 12 Dec: phase II on a PPTI machine
M_PERM, SEED = 1000, 0


def laplacian(conns: np.ndarray, N: int):
    """Zhou Laplacian with unit weights on the inputs with >= 1 connection, as eda_phase1.roughness; returns (L, keep)."""
    c = np.asarray(conns)
    size = (c >= 0).sum(1)
    deg = np.bincount(c[c >= 0].astype(np.int64), minlength=N)
    keep = np.flatnonzero(deg > 0)
    idx = np.full(N, -1, np.int64)
    idx[keep] = np.arange(len(keep))
    n = len(keep)
    A = np.zeros(n * n)
    dv = np.zeros(n)
    for k in np.unique(size[size >= 2]):
        Mk = idx[np.sort(c[size == k], axis=1)[:, -k:].astype(np.int64)]      # padding (-1) sorts first
        dv += np.bincount(Mk.ravel(), minlength=n)
        for a in range(k):
            for b in range(k):
                A += np.bincount(Mk[:, a] * n + Mk[:, b], minlength=n * n) / k
    s = 1.0 / np.sqrt(dv)
    return np.eye(n) - s[:, None] * A.reshape(n, n) * s[None, :], keep


def null(L: np.ndarray, yk: np.ndarray, M: int = M_PERM, seed: int = SEED) -> dict:
    yt = yk - yk.mean()
    ss = float(yt @ yt)
    n = len(yt)
    if n < 2 or ss <= 0:
        return {"n_kept": n, "label_ss": ss}                  # R undefined, as in eda_phase1.roughness
    R = float(yt @ L @ yt / ss)
    if n < 3:
        return {"roughness": R, "roughness_z": None, "n_kept": n}   # two inputs: every permutation gives the same R
    C = np.eye(n) - 1.0 / n
    mean = float(np.trace(C @ L @ C) / (n - 1))
    rng = np.random.default_rng(seed)
    vals = np.empty(M)
    for i in range(0, M, 100):
        Y = np.stack([yt[rng.permutation(n)] for _ in range(min(100, M - i))])
        vals[i:i + len(Y)] = np.einsum("mi,ij,mj->m", Y, L, Y) / ss
    sd = float(vals.std(ddof=1))
    return {"roughness": R, "null_mean": mean, "null_mean_mc": float(vals.mean()), "null_sd": sd,
            "roughness_z": (R - mean) / sd if sd > 0 else None, "n_kept": n, "M": M}


def one(task: str) -> dict:
    z = np.load(E.find("layer0", f"{E.fname(task)}.npz"))
    N = int(z["D"].shape[0])
    d = P.load_problem(task)
    y = d["y"][np.flatnonzero(d["split"] == "TRAIN")].astype(float)
    L, keep = laplacian(z["conns"], N)
    return {"task": task, **null(L, y[keep])}


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)["task"] for f in OUT.glob("rn_*.jsonl") for l in f.open() if l.strip()}
    with (OUT / f"rn_{J}of{K}.jsonl").open("a") as f:
        # 13 Dec: split the task list itself, not the list of tasks still to do: the parts start at slightly different
        # times, each computed "have" at its own start, so [todo][J::K] shifted between parts (15 tasks done twice and
        # 15 never on ppti-14-502-01). Splitting the full list is the same for every part.
        for t in [t for i, t in enumerate(E.done_tasks()) if i % K == J and t not in have]:
            r = json.loads(E.find("rows", f"{E.fname(t)}.json").read_text())
            if r["layer0_edges"] + r["layer0_triangles"] > 20_000_000 and os.environ.get("DALAS_LARGE_NODE") != "1":
                continue                                 # LSST classes 16 and 42: run on a PPTI node with DALAS_LARGE_NODE=1
            try:
                o = one(t)
            except Exception as e:  # noqa: BLE001
                o = {"task": t, "error": repr(e)[:300]}
            f.write(json.dumps(o) + "\n")
            f.flush()


def checks() -> bool:
    import itertools
    ok = True
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(20):                                  # 1. the Laplacian equals eda_phase1.zhou_lowmem
        N = int(rng.integers(6, 15))
        rows = [sorted(rng.choice(N, size=int(rng.integers(2, 4)), replace=False)) for _ in range(30)]
        c = np.full((len(rows), 3), -1, np.int16)
        for i, r in enumerate(rows):
            c[i, :len(r)] = r
        L, keep = laplacian(c, N)
        idx = {v: k for k, v in enumerate(keep)}
        ref = E.zhou_lowmem(len(keep), [[idx[v] for v in r] for r in rows])
        worst = max(worst, float(np.abs(L - ref).max()))
    good = worst < 1e-12
    ok &= good
    print(f"Laplacian vs eda_phase1.zhou_lowmem, 20 random hypergraphs: max difference {worst:.1e}", "ok" if good else "FAIL")
    N = 7                                                # 2. exact mean and spread over all 5040 permutations
    rows = [sorted(rng.choice(N, size=int(rng.integers(2, 4)), replace=False)) for _ in range(12)] + [[i, (i + 1) % N] for i in range(N)]
    c = np.full((len(rows), 3), -1, np.int16)
    for i, r in enumerate(rows):
        c[i, :len(r)] = sorted(r)
    L, keep = laplacian(c, N)
    y = rng.normal(size=len(keep))
    yt = y - y.mean()
    allv = np.array([yt[list(p)] @ L @ yt[list(p)] / (yt @ yt) for p in itertools.permutations(range(len(keep)))])
    o = null(L, y, M=20000)
    good = abs(o["null_mean"] - allv.mean()) < 1e-12 and abs(o["null_sd"] / allv.std(ddof=0) - 1) < 0.03
    ok &= good
    print(f"7 inputs, all permutations: exact mean {allv.mean():.6f} vs formula {o['null_mean']:.6f}; sd {allv.std():.4f} vs "
          f"Monte Carlo {o['null_sd']:.4f}", "ok" if good else "FAIL")
    stored = {}                                          # 3. R equals the pass's roughness on real problems
    for f in (HERE.parent / "results" / "eda_phase1_full").glob("checks_*.jsonl"):
        for l in f.open():
            if l.strip():
                q = json.loads(l)
                if q.get("roughness") is not None:
                    stored[q["task"]] = q["roughness"]
    picks = [t for t in E.done_tasks() if t in stored][::40][:12]
    worst = 0.0
    for t in picks:
        q = one(t)
        worst = max(worst, abs(q["roughness"] - stored[t]))
        if abs(q["null_mean"] - q["null_mean_mc"]) > 5 * q["null_sd"] / math.sqrt(q["M"]):
            worst = max(worst, 1.0)
    good = worst < 1e-10
    ok &= good
    print(f"{len(picks)} real problems: R vs the pass's roughness, max difference {worst:.1e}; exact mean within Monte Carlo error",
          "ok" if good else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    if sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    run(int(sys.argv[2]), int(sys.argv[3]))
