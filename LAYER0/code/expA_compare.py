"""expA_compare.py — convergence speed, and the overlaps against the glued Connectome (17 Nov 2026).

Charbel (20:33) asked for both "the way it should"; the definitions are the standard ones:
  1. convergence_speed  iterations until the loss has covered 90 % of its total decrease over the run (time to
                        target); also the empirical linear rate, the slope of log(L_k - L_end) over the first half
                        of the run (Q-linear convergence, Nocedal & Wright, Numerical Optimization, ch. 2).
  2. gluing test        the restricted-overlap matrix K (presheaf) against the pairwise affinity of the Connectome,
                        Theta = I - Delta with Delta Zhou's Laplacian (Zhou, Huang & Schoelkopf 2006), off the diagonal:
                        kernel alignment A(K, Theta) = <K, Theta>_F / (|K|_F |Theta|_F) (Cristianini, Shawe-Taylor,
                        Elisseeff & Kandola 2001), K and Theta centred; significance by a Mantel test (Mantel 1967),
                        999 permutations of the inputs.
Outputs in results/comparison/: convergence.csv, gluing.csv.
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expA_circuits as E
from connectome_build import load_layers, optimal_radius, layer0_at_radius, connectome
from layer0_build import intrinsic_cech
from layer1_build import zhou_laplacian
from layer0_concentration import tfim_task_ids, describe
R = HERE.parent / "results"; OUT = R / "comparison"; OUT.mkdir(exist_ok=True)

def convergence(curve):
    c = np.asarray(curve); drop = c[0] - c[-1]
    t90 = int(np.argmax(c <= c[0] - 0.9 * drop)) if drop > 0 else 0
    half = len(c) // 2; g = c[:half] - c[-1]; ok = g > 1e-12
    rate = float(np.exp(np.polyfit(np.arange(half)[ok], np.log(g[ok]), 1)[0])) if ok.sum() > 2 else float("nan")
    return t90, rate

def centred(M):
    n = len(M); H = np.eye(n) - 1.0 / n; return H @ M @ H

def alignment(A, B):
    A, B = centred(A), centred(B); iu = np.triu_indices(len(A), 1)
    a, b = A[iu], B[iu]; return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def mantel(A, B, rng, perms=999):
    iu = np.triu_indices(len(A), 1); a = A[iu]; obs = np.corrcoef(a, B[iu])[0, 1]; hits = 0
    for _ in range(perms):
        p = rng.permutation(len(A)); hits += np.corrcoef(a, B[np.ix_(p, p)][iu])[0, 1] >= obs
    return float(obs), (hits + 1) / (perms + 1)

def main():
    curves = np.load(R / "expA_circuits" / "curves.npz"); rows = []
    for r in csv.DictReader(open(R / "expA_circuits" / "runs.csv")):
        key = f"{r['n']}_{r['window']}_{r['observable']}_{r['depth']}"; t90, rate = convergence(curves[key])
        rows.append({**{k: r[k] for k in ("task_id", "n", "window", "observable", "depth", "L")}, "iters_to_90pct": t90, "linear_rate": rate})
    with open(OUT / "convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    gpath = OUT / "gluing.csv"
    done = {r["task_id"] for r in csv.DictReader(open(gpath))} if gpath.exists() else set()
    for task in [t for t in tfim_task_ids() if ":TFIM-periodic:" in t]:
        if task in done:
            continue
        rng = np.random.default_rng(sum(map(ord, task))); out = []
        d = load_layers(task); st = intrinsic_cech(d["D"])
        rs = optimal_radius([iv for dim in (0, 1) for iv in st.persistence_intervals_in_dimension(dim)])[0]
        l0 = layer0_at_radius(st, rs); N = len(d["h"])
        for obs in E.OBS:
            for label, L in E.depths(E.dla_dimension(d["n"])).items():
                conns, weights, _ = connectome(d, l0, L)
                for reading, w_ in weights.items():
                    Theta = np.eye(N) - zhou_laplacian(N, conns, w_)
                    for theta in ("random", "trained"):
                        z = np.load(R / "presheaf" / f"{task.replace(':', '_')}__{obs}__{label}__{theta}.npz")
                        for kind in ("single", "pair"):
                            K = z[f"K_{kind}"]; r_, p = mantel(K, Theta, rng)
                            out.append({"task_id": task, "n": d["n"], "window": d["window"], "observable": obs, "depth": label,
                                        "reading": reading, "theta": theta, "sigma": kind, "alignment": alignment(K, Theta),
                                        "mantel_r": r_, "mantel_p": p})
        new = not gpath.exists()
        with open(gpath, "a", newline="") as f:          # saved after each problem (resumable)
            w = csv.DictWriter(f, fieldnames=list(out[0])); new and w.writeheader(); w.writerows(out)
        print(task, flush=True)

if __name__ == "__main__":
    main()
