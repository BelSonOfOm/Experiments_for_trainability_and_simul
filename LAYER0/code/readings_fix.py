"""readings_fix.py — log g and zc_gap recomputed on the merged phase 1 (25 Nov 2026), alongside the readings pass.

WHY: two readings of eda_phase1.py are corrected without rerunning the pass (LOG.md, 25 Nov).
  log g    eda_phase1 builds the classical kernel K_C on the raw coefficients of M(x), but the classical learner
           (dataset_run.kernel_ridge) standardises them (StandardScaler fitted on TRAIN) and its tuned gamma belongs to
           the standardised inputs. Huang et al. (Nat. Commun. 12, 2631, 2021) compare the circuit's kernel with the
           kernel of the classical model it is set against, so K_C is built here on the inputs as that learner sees
           them: K_C(i, j) = exp(-gamma |u_i - u_j|^2), u = standardised coefficients, (alpha, gamma) as stored. The rest
           is unchanged: g = sqrt(|| sqrt(K_g) (K_C + alpha I)^-1 sqrt(K_g) ||_2), K_g = V V^T rescaled to trace N.
  zc_gap   the 21 Nov definition takes the C-weighted Zhou spectrum when ONE action reading exists. With several
           generators acting (spin chains; COVARIANCE since the per-term circuits) the readings are the layers of a
           multiplex on the same connections. The gap of a multiplex is the algebraic connectivity of its supra-Laplacian,
           which depends on a coupling D between layers: 2D for weak coupling (independent of the structure), the gap
           of the aggregated network for strong coupling (Gomez et al., PRL 110, 028701, 2013; Sole-Ribalta et al.,
           PRE 88, 032807, 2013, for M > 2 layers). Nothing here fixes D, so the parameter-free reading is the
           aggregate: zc_gap = smallest eigenvalue above 1e-9 of the Zhou Laplacian of the Connectome at depth "at"
           weighted by the SUM of its action readings (each as pipeline.connectome_weights gives it). Zhou's Laplacian
           is unchanged when all weights are scaled, so sum and mean agree. With one action reading this IS the
           21 Nov zc_gap. Limit: Gomez et al. prove the limit for the graph Laplacian, not Zhou's hypergraph one.
WHAT, per problem of results/phase1 (one JSON line in results/readings_fix/fix_JofK.jsonl):
  log_g_std (only where dim g finished), zc_gap_agg, the number of action readings, and two per-problem checks:
  single_diff = |recomputed - stored| zc_gap where one action reading exists (must be ~0: same definition), and
  rebuild_diff = max |recomputed - stored| eigenvalue of the first action reading (the rebuild is faithful).
Usage (from LAYER0/code):  python3 readings_fix.py checks      known answers
                           python3 readings_fix.py run K J     shard J of K (resumable)
                           python3 readings_fix.py summary
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ["DALAS_EDA_PHASE1"] = "1"                     # read the merged phase 1, as the pass does
import numpy as np
from scipy.linalg import sqrtm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eda_phase1 as E          # noqa: E402  (find, fname, done_tasks: the pass's own helpers)
import pipeline as P            # noqa: E402
import dataset_run as DR        # noqa: E402
import law_bounds as LB         # noqa: E402
import fast_lie                 # noqa: E402

OUT = (Path(os.environ["DALAS_READINGS_ROOT"]) / "readings" / os.environ.get("DALAS_FIX_SUB", "readings_fix")) \
    if os.environ.get("DALAS_READINGS_ROOT") else HERE.parent / "results" / "readings_fix"     # 12 Dec: phase II on a PPTI machine
# 18 Dec (audit): DALAS_FIX_SUB=readings_fix_vp writes a second pass apart, after kernel ridge's hyperparameters were
# chosen again with the scaler inside the folds (log g uses them); the first pass stays as it was.
GAP_TOL = 1e-9                  # as eda_phase1 (zc_gap: eigenvalues above 1e-9)


def standardised_train(d: dict, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """The TRAIN inputs exactly as dataset_run.kernel_ridge sees them: coefficients of TRAIN + TEST, scaler fitted on TRAIN."""
    from sklearn.preprocessing import StandardScaler
    X, _ = DR.coefficient_matrix([d["paulis"][i] for i in tr] + [d["paulis"][i] for i in te])
    N = len(tr)
    return StandardScaler().fit(X[:N]).transform(X[:N])


def gaussian_kernel(A: np.ndarray, gamma: float) -> np.ndarray:
    sq = (A * A).sum(1)
    return np.exp(-gamma * np.maximum(sq[:, None] + sq[None, :] - 2 * A @ A.T, 0.0))


def log_g_std(d, r, tr, te) -> float:
    n = d["n"]
    st = P.encode(d, tr)
    gens = P.generators(d)
    basis = fast_lie.lie_basis(gens, n, max_dim=r["dim_g"])["basis"]
    if len(basis) != r["dim_g"]:                         # 14 Dec: the fallback of eda_phase1.py (13 Dec), same reason
        pl = P.lie_basis(gens)
        basis = pl["basis"] if pl["finished"] and len(pl["basis"]) == r["dim_g"] else basis
    if len(basis) != r["dim_g"]:
        raise RuntimeError(f"fast Lie basis dim {len(basis)} != stored dim_g {r['dim_g']}")
    C, names, _ = LB.lie_coords(basis)
    V = LB.v_vectors(st, n, C, names)
    G = V @ V.T
    N = len(tr)
    prm = r["classical_krr"]["params"]
    KC = gaussian_kernel(standardised_train(d, tr, te), prm["gamma"])
    rK = np.real(sqrtm(G * (N / np.trace(G))))
    M = rK @ np.linalg.solve(KC + prm["alpha"] * np.eye(N), rK)
    return 0.5 * math.log(max(np.linalg.norm(M, 2), 1e-300))


def layer0_dict(task: str):
    z = np.load(E.find("layer0", f"{E.fname(task)}.npz"))
    l0 = {"edges": {}, "triangles": {}}
    for cc, v in zip(z["conns"], z["values"]):
        cc = tuple(int(x) for x in cc if x >= 0)
        l0["edges" if len(cc) == 2 else "triangles"][cc] = float(v)
    return z["D"], l0


def smallest_above(ev: np.ndarray) -> float | None:
    nz = np.sort(ev)[np.sort(ev) > GAP_TOL]
    return float(nz[0]) if len(nz) else None


def zc_gap_agg(d, r, tr, task) -> dict:
    gens = P.generators(d)
    N = len(tr)
    D, l0 = layer0_dict(task)
    C = P.action_C(d, tr, gens)
    conns1 = P.layer1_connections(N, r["depths"]["at"], gens, d["type"] in P.ENCODED, C, "fixed")
    conns, weights, _ = P.connectome_weights(D, l0, conns1, gens)
    keys = [k for k in weights if k.startswith("C_")]
    o = {"n_action_readings": len(keys)}
    if not keys:
        return o | {"zc_gap_agg": None}
    w = np.sum([weights[k] for k in keys], axis=0)
    o["zc_gap_agg"] = smallest_above(np.linalg.eigvalsh(P.zhou_laplacian_sparse(N, conns, w)))
    arr = E.find("arrays", f"{E.fname(task)}.npz")
    if arr is not None:
        z = np.load(arr, allow_pickle=True)
        stored = f"zhou_{keys[0]}_at"
        if stored in z.files:
            ev = np.linalg.eigvalsh(P.zhou_laplacian_sparse(N, conns, weights[keys[0]]))
            o["rebuild_diff"] = float(np.max(np.abs(np.sort(ev) - np.sort(z[stored].astype(float)))))
            if len(keys) == 1:
                s = smallest_above(z[stored].astype(float))
                o["single_diff"] = None if s is None or o["zc_gap_agg"] is None else abs(s - o["zc_gap_agg"])
    return o


def one(task: str) -> dict:
    r = json.loads(E.find("rows", f"{E.fname(task)}.json").read_text())
    d = P.load_problem(task)
    tr = np.flatnonzero(d["split"] == "TRAIN")
    te = np.flatnonzero(d["split"] == "TEST")
    o = {"task": task, "type": r["type"], "n": r["n"]}
    if r.get("dim_g_finished"):
        try:
            o["log_g_std"] = log_g_std(d, r, tr, te)
        except Exception as e:  # noqa: BLE001
            o["log_g_error"] = repr(e)[:200]
    try:
        o.update(zc_gap_agg(d, r, tr, task))
    except Exception as e:  # noqa: BLE001
        o["zc_error"] = repr(e)[:200]
    return o


def bad(o: dict) -> bool:
    return any(k in o for k in ("error", "log_g_error", "zc_error"))


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = set()                                 # 26 Nov: done = a line without any error; the rest split evenly
    for f in OUT.glob("fix_*.jsonl"):
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                if not bad(o):
                    have.add(o["task"])
    out = OUT / f"fix_{J}of{K}.jsonl"
    for t in [t for i, t in enumerate(E.done_tasks()) if i % K == J and t not in have]:   # 13 Dec: stable split (roughness_null.py)
        t0 = time.time()
        try:
            o = one(t)
        except Exception as e:  # noqa: BLE001  (26 Nov: a missing row file killed 8 shards)
            o = {"task": t, "error": repr(e)[:300]}
        o["sec"] = round(time.time() - t0, 1)
        with out.open("a") as f:
            f.write(json.dumps(o, default=float) + "\n")
        print(f"{o['sec']:7.1f}s  {t}", flush=True)


def summary() -> None:
    best = {}                                    # one line per task, a line without error preferred
    for o in (json.loads(l) for f in sorted(OUT.glob("fix_*.jsonl")) for l in f.open() if l.strip()):
        if o["task"] not in best or bad(best[o["task"]]) or not bad(o):
            best[o["task"]] = o
    L = list(best.values())
    print(len(L), "of", len(E.done_tasks()), "problems")
    print("log g errors:", sum("log_g_error" in o for o in L), "| zc errors:", sum("zc_error" in o for o in L))
    sd = [o["single_diff"] for o in L if o.get("single_diff") is not None]
    rd = [o["rebuild_diff"] for o in L if o.get("rebuild_diff") is not None]
    print(f"single-reading zc_gap vs stored: {len(sd)} problems, worst {max(sd, default=0):.2e}")
    print(f"rebuilt spectrum vs stored: {len(rd)} problems, worst {max(rd, default=0):.2e}")


def checks() -> bool:
    ok = True
    # 1. Zhou's Laplacian does not change when every weight is multiplied by the same constant (sum = mean)
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20):
        N = int(rng.integers(5, 12))
        conns = [{"vertices": tuple(sorted(rng.choice(N, size=int(rng.integers(1, 4)), replace=False)))} for _ in range(25)]
        conns += [{"vertices": (i,)} for i in range(N)]
        w = rng.uniform(0.1, 2.0, len(conns))
        worst = max(worst, np.max(np.abs(P.zhou_laplacian_sparse(N, conns, w) - P.zhou_laplacian_sparse(N, conns, 3.7 * w))))
    good = worst < 1e-12
    ok &= good
    print(f"Zhou Laplacian, weights x 3.7, 20 random hypergraphs: max difference {worst:.1e}", "ok" if good else "FAIL")
    # 2. the standardised kernel is the learner's own: refit at the stored (alpha, gamma), get the stored test MSE back
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.preprocessing import StandardScaler
    tasks = E.done_tasks()
    for t in [x for x in tasks if x.startswith("MOABB:BNCI2014_001:n=4")][:1] + [x for x in tasks if ":3-SAT:" in x][:1]:
        r = json.loads(E.find("rows", f"{E.fname(t)}.json").read_text())
        d = P.load_problem(t)
        tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
        N = len(tr)
        X, _ = DR.coefficient_matrix([d["paulis"][i] for i in tr] + [d["paulis"][i] for i in te])
        sc = StandardScaler().fit(X[:N])
        A, B = sc.transform(X[:N]), sc.transform(X[N:])
        prm = r["classical_krr"]["params"]
        m = KernelRidge(kernel="rbf", alpha=prm["alpha"], gamma=prm["gamma"]).fit(A, d["y"][tr].astype(float))
        mse = float(np.mean((m.predict(B) - d["y"][te].astype(float)) ** 2))
        kdiff = float(np.max(np.abs(gaussian_kernel(standardised_train(d, tr, te), prm["gamma"]) - rbf_kernel(A, gamma=prm["gamma"]))))
        good = abs(mse - r["classical_krr"]["test_mse"]) < 1e-9 and kdiff < 1e-12
        ok &= good
        print(f"{t}: refit test MSE {mse:.12f} vs stored {r['classical_krr']['test_mse']:.12f}, kernel diff {kdiff:.1e}",
              "ok" if good else "FAIL")
    # 3. zc_gap: one action reading -> the stored 21 Nov value; several -> each rebuilt spectrum equals the stored one
    for t in [x for x in tasks if ":3-SAT:" in x and ":n=4:" in x][:1] + [x for x in tasks if x.startswith("MOABB:BNCI2014_001:n=4")][:1]:
        r = json.loads(E.find("rows", f"{E.fname(t)}.json").read_text())
        d = P.load_problem(t)
        tr = np.flatnonzero(d["split"] == "TRAIN")
        o = zc_gap_agg(d, r, tr, t)
        good = o.get("rebuild_diff", 1) < 1e-5 and (o["n_action_readings"] > 1 or o.get("single_diff", 1) < 1e-5)
        ok &= good
        print(f"{t}: {o}", "ok" if good else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "checks":
        sys.exit(0 if checks() else 1)
    elif cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summary()
