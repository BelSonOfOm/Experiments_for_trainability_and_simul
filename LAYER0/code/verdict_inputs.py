"""verdict_inputs.py — what the verdict of READINGS_LOCKED.md (sections of 11 and 12 Dec) needs from each problem
(12 Dec 2026; LOG.md 11 Dec items 7 and 9, 12 Dec). No verdict is formed here and no value is printed; the family-level
rules (barren plateau, growth of 𝔤) are applied when the final table is assembled (build_dataset.py).

WHAT, per problem (one JSON line in ROOT/readings/verdict/vi_JofK.jsonl), all at depth "at" with the trained observable:
  var_y          Var(y) of the training labels, the mean squared error of predicting their mean (the scale of 7 Dec);
  close_001/005/010   how many of the restarts end within 0.01, 0.05, 0.10 Var(y) of the best one (7 Dec);
  restarts, mean_var_f, var_grad_first   the stored variance runs (500 random starts): mean_var_f is Gil-Fuster et al.'s
                 Definition 2 quantity (arXiv:2406.07072v3), read across n in build_dataset.py;
  dm_krr, dm_lewis   the comparison of the circuit with each named classical learner on the same test inputs: d_i =
                 (f_q(x_i) − y_i)² − (f_c(x_i) − y_i)², the Diebold–Mariano statistic (J. Bus. Econ. Stat. 13, 253, 1995)
                 with the small-sample correction of Harvey, Leybourne and Newbold (Int. J. Forecast. 13, 281, 1997) for
                 one-step forecasts, DM* = DM sqrt((T − 1)/T), against Student's t with T − 1 degrees of freedom; one-sided
                 p for "the circuit's test loss is lower"; the circuit beats the learner when p < 0.05 (7 Dec).
  The circuit's test predictions are recomputed from the stored angles and weights of its best restart (pipeline.Circuit,
  double precision), the classical ones by refitting each learner at its stored hyperparameters exactly as
  dataset_run.classical does (KRR: StandardScaler on TRAIN, Gaussian kernel; Lewis et al.: the same features and seed).
  Known answers on every problem: each recomputed test loss must equal the stored one (q_repro, krr_repro, lewis_repro:
  relative differences; the circuit was trained on the card in single precision, so its tolerance is 1e-4).
Usage (from LAYER0/code; ROOT = DALAS_READINGS_ROOT, the folder holding rows/, arrays/):
  python3 verdict_inputs.py checks      known answers of the statistic
  python3 verdict_inputs.py run K J     part J of K (resumable)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(os.environ.get("DALAS_READINGS_ROOT", HERE.parent / "results" / "phase1"))
OUT = ROOT / "readings" / "verdict"


def dm_hln(lq: np.ndarray, lc: np.ndarray) -> dict:
    """one-sided Diebold–Mariano test, Harvey–Leybourne–Newbold correction (h = 1): is the circuit's loss lower?"""
    from scipy.stats import t as student
    d = np.asarray(lq, float) - np.asarray(lc, float)
    T = len(d)
    g0 = float(np.mean((d - d.mean()) ** 2))
    if T < 3 or g0 <= 0:
        return {"T": T, "dbar": float(d.mean()) if T else None, "dm": None, "p": None, "beats": None}
    dm = float(d.mean() / math.sqrt(g0 / T)) * math.sqrt((T - 1) / T)
    p = float(student.cdf(dm, T - 1))
    return {"T": T, "dbar": float(d.mean()), "dm": dm, "p": p, "beats": bool(p < 0.05)}


def one(task: str) -> dict:
    import pipeline as P
    import dataset_run as DR
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import StandardScaler
    fn = DR.safe(task)
    r = json.loads((ROOT / "rows" / f"{fn}.json").read_text())
    d = P.load_problem(task)
    n = d["n"]
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
    var_y = float(np.mean((y_tr - y_tr.mean()) ** 2))
    b = r["behaviour"]["trained|at"]
    fin = np.array([x["final_loss"] for x in b["runs"]])
    best = float(fin.min())
    o = {"task": task, "type": r["type"], "n": n, "N": len(tr), "N_test": len(te), "var_y": var_y, "restarts": len(fin),
         "depth_at": b["L"], "mean_var_f": b.get("mean_var_f"), "var_grad_first": b.get("var_grad_first")}
    for thr, key in ((0.01, "close_001"), (0.05, "close_005"), (0.10, "close_010")):
        o[key] = int(np.sum(fin <= best + thr * var_y))
    # the circuit's test predictions, best restart
    k_best = int(np.argmin(fin))
    z = np.load(ROOT / "arrays" / f"{fn}.npz", allow_pickle=True)
    ang, w = z[f"angles_trained_at_{k_best}"], z[f"w_trained_at_{k_best}"]
    circ = P.Circuit(P.generators(d), n)
    fq = w @ circ.outputs(circ.run(P.encode(d, te), ang))
    lq = (fq - y_te) ** 2
    stored = b["runs"][k_best]["test_loss"]
    o["q_repro"] = float(abs(lq.mean() - stored) / max(abs(stored), 1e-12))
    # the classical learners, refitted at their stored hyperparameters
    p_tr, p_te = [d["paulis"][i] for i in tr], [d["paulis"][i] for i in te]
    X, _ = DR.coefficient_matrix(p_tr + p_te)
    N = len(tr)
    sc = StandardScaler().fit(X[:N])
    prm = r["classical_krr"]["params"]
    fc = KernelRidge(kernel="rbf", alpha=prm["alpha"], gamma=prm["gamma"]).fit(sc.transform(X[:N]), y_tr).predict(sc.transform(X[N:]))
    lc = (fc - y_te) ** 2
    o["krr_repro"] = float(abs(lc.mean() - r["classical_krr"]["test_mse"]) / max(abs(r["classical_krr"]["test_mse"]), 1e-12))
    o["dm_krr"] = dm_hln(lq, lc)
    if r.get("classical_lewis"):
        from sklearn.linear_model import LassoCV
        from sklearn.model_selection import KFold
        pl = r["classical_lewis"]["params"]
        Fm = DR.lewis_features(p_tr + p_te, n, pl["delta"], 20, pl["gamma"], np.random.default_rng(0), d["chain"])
        fl = LassoCV(cv=KFold(5, shuffle=True, random_state=0), max_iter=20000).fit(Fm[:N], y_tr).predict(Fm[N:])
        ll = (fl - y_te) ** 2
        o["lewis_repro"] = float(abs(ll.mean() - r["classical_lewis"]["test_mse"]) / max(abs(r["classical_lewis"]["test_mse"]), 1e-12))
        o["dm_lewis"] = dm_hln(lq, ll)
    o["repro_ok"] = bool(o["q_repro"] < 1e-4 and o["krr_repro"] < 1e-8 and o.get("lewis_repro", 0.0) < 1e-8)
    return o


def one_vp(task: str, override: dict | None = None) -> dict:
    """18 Dec 2026 (audit): the verdict's inputs from the training with the readout solved (dataset_run.behaviour_vp).
    close_*: from the RESTARTS runs of behaviour_vp (ridge 0, 500 steps), within t Var(y) of the best, as before.
    The circuit's TEST predictions are those of the comparison learner (5-fold CV on TRAIN over steps and readout
    ridge, as kernel ridge is tuned), stored by the run (array vp_cmp_f_te); they are recomputed here from its stored
    angles and readout as a reproduction check. Kernel ridge refitted at its stored hyperparameters (its scaler fitted
    inside the folds since 18 Dec; the final fit, scaler on all of TRAIN, is the same as before), Lewis et al. as before."""
    import pipeline as P
    import dataset_run as DR
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import StandardScaler
    fn = DR.safe(task)
    r = json.loads((ROOT / "rows" / f"{fn}.json").read_text())
    d = P.load_problem(task)
    n = d["n"]
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
    var_y = float(np.mean((y_tr - y_tr.mean()) ** 2))
    b = r["behaviour_vp"]["trained|at"]
    fin = np.array([x["final_loss"] for x in b["runs"]])
    if override is not None:                     # 21 Dec (fix_f64): the double-precision losses of the same restarts
        fin = np.asarray(override["fin"], float)
    best = float(fin.min())
    o = {"task": task, "type": r["type"], "n": n, "N": len(tr), "N_test": len(te), "var_y": var_y, "restarts": len(fin),
         "depth_at": b["L"], "vp": True}
    for thr, key in ((0.01, "close_001"), (0.05, "close_005"), (0.10, "close_010")):
        o[key] = int(np.sum(fin <= best + thr * var_y))
    fx = r["behaviour"].get("fixed|at") or {}
    o["mean_var_f_fixed"] = fx.get("mean_var_f")
    z = np.load(ROOT / "arrays" / f"{fn}.npz", allow_pickle=True)
    fq = np.asarray(z["vp_cmp_f_te"], float)
    circ = P.Circuit(P.generators(d), n)
    fq2 = np.asarray(z["vp_cmp_w"], float) @ circ.outputs(circ.run(P.encode(d, te), np.asarray(z["vp_cmp_angles"], float)))
    o["q_repro"] = float(np.max(np.abs(fq - fq2)))
    if override is not None:                     # 21 Dec (fix_f64): predictions recomputed in double precision there
        o["q_f32_minus_f64"] = float(np.max(np.abs(fq - np.asarray(override["f_te"], float))))
        fq = np.asarray(override["f_te"], float)
        o["q_repro"] = 0.0
    lq = (fq - y_te) ** 2
    o["q_test_mse"] = float(lq.mean())
    p_tr, p_te = [d["paulis"][i] for i in tr], [d["paulis"][i] for i in te]
    X, _ = DR.coefficient_matrix(p_tr + p_te)
    N = len(tr)
    sc = StandardScaler().fit(X[:N])
    prm = r["classical_krr"]["params"]
    fc = KernelRidge(kernel="rbf", alpha=prm["alpha"], gamma=prm["gamma"]).fit(sc.transform(X[:N]), y_tr).predict(sc.transform(X[N:]))
    lc = (fc - y_te) ** 2
    o["krr_test_mse"] = float(lc.mean())
    o["krr_repro"] = float(abs(lc.mean() - r["classical_krr"]["test_mse"]) / max(abs(r["classical_krr"]["test_mse"]), 1e-12))
    o["dm_krr"] = dm_hln(lq, lc)
    if r.get("classical_lewis"):
        from sklearn.linear_model import LassoCV
        from sklearn.model_selection import KFold
        pl = r["classical_lewis"]["params"]
        Fm = DR.lewis_features(p_tr + p_te, n, pl["delta"], 20, pl["gamma"], np.random.default_rng(0), d["chain"])
        fl = LassoCV(cv=KFold(5, shuffle=True, random_state=0), max_iter=20000).fit(Fm[:N], y_tr).predict(Fm[N:])
        ll = (fl - y_te) ** 2
        o["lewis_test_mse"] = float(ll.mean())
        o["lewis_repro"] = float(abs(ll.mean() - r["classical_lewis"]["test_mse"]) / max(abs(r["classical_lewis"]["test_mse"]), 1e-12))
        o["dm_lewis"] = dm_hln(lq, ll)
    o["repro_ok"] = bool(o["q_repro"] < 1e-3 and o["krr_repro"] < 1e-8 and o.get("lewis_repro", 0.0) < 1e-8)
    return o


def done_tasks(vp: bool = False) -> list:
    """the rows marked done (vp: those whose behaviour_vp step is ok)."""
    out = []
    for f in sorted((ROOT / "rows").glob("*.json")):
        r = json.loads(f.read_text())
        if (r.get("status") or {}).get("behaviour_vp") == "ok" if vp else r.get("done"):
            out.append(r["task_id"])
    return out


def run(K: int, J: int, vp: bool = False) -> None:
    out_dir = (ROOT / "readings" / "verdict_vp") if vp else OUT       # 18 Dec: the audit's inputs apart from the old ones
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"vi_{J}of{K}.jsonl"
    seen = set()
    if path.exists():
        seen = {json.loads(l)["task"] for l in path.open() if l.strip() and "error" not in json.loads(l)}
    for i, t in enumerate(done_tasks(vp)):
        if i % K != J or t in seen:
            continue
        t0 = time.time()
        try:
            o = one_vp(t) if vp else one(t)
        except Exception as e:  # noqa: BLE001
            o = {"task": t, "error": repr(e)[:300], "trace": traceback.format_exc(limit=3)[-600:]}
        o["seconds"] = round(time.time() - t0, 1)
        with path.open("a") as f:
            f.write(json.dumps(o) + "\n")
        print(t, "ok" if "error" not in o else "ERROR", o["seconds"], flush=True)


def checks() -> bool:
    rng = np.random.default_rng(0)
    ok = True

    def add(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    a = rng.normal(size=200) ** 2
    r1 = dm_hln(a * 0.5, a)                                   # the circuit's losses half the learner's: beats it
    add("DM: losses halved -> beats, p < 1e-6", r1["beats"] and r1["p"] < 1e-6, f"p {r1['p']:.1e}")
    r2 = dm_hln(a, a * 0.5)
    add("DM: losses doubled -> does not beat, p > 0.999", (not r2["beats"]) and r2["p"] > 0.999, f"p {r2['p']:.4f}")
    r3 = dm_hln(a, a)
    add("DM: identical losses -> undefined, not a verdict", r3["dm"] is None and r3["beats"] is None)
    d = rng.normal(size=50)
    r4 = dm_hln(d + 10, np.full(50, 10.0))
    ref = d.mean() / math.sqrt(np.mean((d - d.mean()) ** 2) / 50) * math.sqrt(49 / 50)
    add("DM*: equals mean / sqrt(gamma0 / T) * sqrt((T - 1)/T)", abs(r4["dm"] - ref) < 1e-12, f"{r4['dm']:.6f}")
    sims = [dm_hln(rng.normal(size=30) ** 2, rng.normal(size=30) ** 2)["p"] for _ in range(2000)]
    rate = float(np.mean(np.array(sims) < 0.05))
    add("DM under the null: rejection rate near 5 % (2000 draws, T = 30)", 0.02 < rate < 0.08, f"rate {rate:.3f}")
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "checks"
    if cmd == "checks":
        sys.exit(0 if checks() else 1)
    elif cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "run-vp":                                        # 18 Dec (audit)
        run(int(sys.argv[2]), int(sys.argv[3]), vp=True)
