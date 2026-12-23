"""presheaf_build.py — the presheaf of the Connectome on the periodic TFIM: overlaps of restricted output states.

WHAT THIS FILE DOES (plan approved by Charbel, 17 Nov 2026; decisions of 9 Nov 21:16-21:30 and 17 Nov in LAYER0/LOG.md)
For every periodic problem, observable and depth of experiment A, the 112 x 112 matrices over the TRAIN inputs
    K_sigma(i, j) = Tr(rho_i|sigma rho_j|sigma),   rho_i = U(theta)|psi_i><psi_i|U(theta)^dagger,
for sigma = every single qubit and every pair of neighbouring qubits (k = 2), each stored as the mean over the sigmas
of that kind with the largest deviation from it; at random theta, averaged over the 500 draws of the gradient variance
(same seed, 17 Nov), and at trained theta (results/expA_circuits/trained_angles.npz). The diagonal K(i, i) is the
purity of input i's restricted state. A full matrix holds every pair of inputs, hence the values on layer 0's edges and
on the loss/update connection; how the overlaps test the gluing is Charbel's to define.
  1. full_vectors      symmetric-subspace coordinates -> full 2^n vectors (c @ P^T, inverse of SymSpace.embed);
  2. reduced_states    density matrix of the qubits in sigma for every input (partial trace by reshaping);
  3. overlap_matrix    K(i, j) = sum_ab (rho_i)_ab conj((rho_j)_ab) = Tr(rho_i rho_j) (density matrices are Hermitian);
  4. random_draws      the angle sequence consumed by expA_circuits.variance (with the (a, b) draw of "trained");
  5. presheaf          K at one configuration, random (averaged) or trained theta;
  6. driver            resumable, one .npz per configuration.
KNOWN-ANSWER CHECKS (1e-12 unless stated): reduced_states = explicit partial trace (einsum) on random states, n = 4;
theta = 0 gives the restricted overlaps of the inputs; sigma = all qubits gives |<psi_i|psi_j>|^2 at random theta;
every single qubit, and every pair, gives the same matrix (largest deviation <= 1e-12, checked in every run);
random_draws inside the variance loop reproduces var_grad_first of expA_circuits exactly (n = 4);
1/2^|sigma| <= purity <= 1.
Run:  python3 presheaf_build.py checks
      python3 presheaf_build.py random TASK [BUDGET_SECONDS]     (resumable; configurations already saved are skipped)
      python3 presheaf_build.py trained TASK                      (after experiment A has been run)
Outputs in results/presheaf/: <task>__<observable>__<depth>__<random|trained>.npz, summary.csv,
known_answer_checks.csv, run.log.
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expA_circuits as E                                                  # noqa: E402  (unchanged)
from layer0_concentration import load_tfim, tfim_task_ids, describe        # noqa: E402  (unchanged)

OUT = HERE.parent / "results" / "presheaf"
TOL = 1e-12


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


# ---------------------------------------------------------------- 1-3
def full_vectors(sp, c: np.ndarray) -> np.ndarray:
    """WHAT: full 2^n vectors of states given in the orbit basis of SymSpace (FullSpace: unchanged)."""
    return c @ sp.P.T if hasattr(sp, "P") else c


def reduced_states(psi: np.ndarray, n: int, sigma: tuple) -> np.ndarray:
    """WHAT: (N, 2^|sigma|, 2^|sigma|) density matrices of the qubits in sigma.
    HOW: qubit k is bit k of the basis index (expA_circuits convention); in numpy's C-order reshape bit k is axis
    n - 1 - k; the axes of sigma are moved to the front and the rest is summed over (partial trace)."""
    N = psi.shape[0]
    x = psi.reshape((N,) + (2,) * n)
    axes = [1 + n - 1 - k for k in sigma]
    rest = [a for a in range(1, n + 1) if a not in axes]
    x = np.transpose(x, [0] + axes + rest).reshape(N, 2 ** len(sigma), -1)
    return np.einsum("iar,ibr->iab", x, np.conj(x))


def overlap_matrix(R: np.ndarray) -> np.ndarray:
    """WHAT: K(i, j) = Tr(R_i R_j) for Hermitian R_i, as one matrix product."""
    V = R.reshape(R.shape[0], -1)
    return np.real(V @ np.conj(V).T)


def sigmas(n: int) -> dict:
    """WHAT: the single qubits and the neighbouring pairs of the ring."""
    return {"single": [(k,) for k in range(n)], "pair": [(k, (k + 1) % n) for k in range(n)]}


# ---------------------------------------------------------------- 4-5
def random_draws(L: int, obs: str, rng):
    """WHAT: yields the STARTS angle arrays (L, 2) in the order expA_circuits.variance draws them; for "trained",
    the (a, b) draw that follows each angle draw is consumed as well (it does not change the output states)."""
    for _ in range(E.STARTS):
        angles = rng.uniform(0, 2 * math.pi, size=(L, 2))
        if E.OBS[obs] is None:
            rng.uniform(0, 2 * math.pi, size=2)
        yield angles


def kernels(psi_full: np.ndarray, n: int) -> dict:
    """WHAT: for each kind of sigma, the mean of K over the sigmas of that kind and the largest deviation from it."""
    res = {}
    for kind, sig in sigmas(n).items():
        Ks = np.stack([overlap_matrix(reduced_states(psi_full, n, s)) for s in sig])
        mean = Ks.mean(axis=0)
        res[kind], res[kind + "_dev"] = mean, float(np.max(np.abs(Ks - mean)))
    return res


def presheaf(psi_sym: np.ndarray, sp, angle_list) -> dict:
    """WHAT: K (single, pair) averaged over the given angle arrays; deviation = largest over all draws."""
    acc, dev, m = None, {"single_dev": 0.0, "pair_dev": 0.0}, 0
    for angles in angle_list:
        out = full_vectors(sp, E.run_circuit(psi_sym, angles, sp))
        k = kernels(out, sp.n)
        acc = {key: k[key] for key in ("single", "pair")} if acc is None else \
            {key: acc[key] + k[key] for key in acc}
        dev = {key: max(dev[key], k[key]) for key in dev}
        m += 1
    return {**{key: v / m for key, v in acc.items()}, **dev, "draws": m}


# ---------------------------------------------------------------- 6. driver
def configurations(task: str):
    info = describe(task)
    dim = E.dla_dimension(info["n"])
    for oi, obs in enumerate(E.OBS):
        for di, (label, L) in enumerate(E.depths(dim).items()):
            seed = [info["n"], ("far", "near").index(info["window"]), oi, di]
            yield obs, label, L, seed


def run(task: str, kind: str, budget: float) -> str:
    info = describe(task)
    n = info["n"]
    d = load_tfim(task)
    sp = E.SymSpace(n)
    psi = sp.embed(d["states"][d["split"] == "TRAIN"])
    trained = np.load(HERE.parent / "results" / "expA_circuits" / "trained_angles.npz") if kind == "trained" else None
    t0 = time.time()
    for obs, label, L, seed in configurations(task):
        path = OUT / f"{task.replace(':', '_')}__{obs}__{label}__{kind}.npz"
        if path.exists():
            continue
        if time.time() - t0 > budget:
            return "paused"
        t = time.time()
        if kind == "random":
            res = presheaf(psi, sp, random_draws(L, obs, np.random.default_rng(seed + [1])))
        else:
            res = presheaf(psi, sp, [trained[f"{n}_{info['window']}_{obs}_{label}"]])
        np.savez(path, K_single=res["single"], K_pair=res["pair"])
        row = {"task_id": task, "n": n, "window": info["window"], "observable": obs, "depth": label, "L": L,
               "theta": kind, "draws": res["draws"], "dev_single": res["single_dev"], "dev_pair": res["pair_dev"],
               "symmetry_check_pass": max(res["single_dev"], res["pair_dev"]) <= TOL,
               "seconds": round(time.time() - t, 1)}
        new = not (OUT / "summary.csv").exists()
        with open(OUT / "summary.csv", "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
        log(f"{path.name}: {row}")
    return "done"


# ---------------------------------------------------------------- checks
def checks() -> list:
    res = []

    def add(name, worst, ok=None):
        res.append({"check": name, "worst": worst, "pass": bool(worst <= TOL if ok is None else ok)})

    rng = np.random.default_rng(0)
    n = 4
    psi = rng.normal(size=(3, 2 ** n)) + 1j * rng.normal(size=(3, 2 ** n))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    worst = 0.0
    letters = "abcdefgh"
    for sig in [(0,), (2,), (0, 1), (3, 0), (1, 3)]:
        R = reduced_states(psi, n, sig)
        for i in range(3):
            rho = np.outer(psi[i], np.conj(psi[i])).reshape((2,) * (2 * n))  # axes: bits n-1..0, then again
            ax = [n - 1 - k for k in sig]
            keep = {a: letters[j] for j, a in enumerate(ax)}
            keep2 = {a: letters[4 + j] for j, a in enumerate(ax)}
            ins = [keep.get(a, "wxyz"[a]) for a in range(n)] + [keep2.get(a, "wxyz"[a]) for a in range(n)]
            outs = "".join(keep[a] for a in ax) + "".join(keep2[a] for a in ax)
            r = np.einsum("".join(ins) + "->" + outs, rho).reshape(2 ** len(sig), 2 ** len(sig))
            worst = max(worst, float(np.max(np.abs(r - R[i]))))
    add("reduced_states = explicit partial trace (random states, n = 4)", worst)

    task = sorted(t for t in tfim_task_ids() if ":TFIM-periodic:n=4:" in t)[0]
    d = load_tfim(task)
    sp = E.SymSpace(4)
    p = sp.embed(d["states"][d["split"] == "TRAIN"])
    full_in = full_vectors(sp, p)
    k0 = presheaf(p, sp, [np.zeros((3, 2))])
    ki = kernels(full_in, 4)
    add(f"{task}: theta = 0 gives the inputs' restricted overlaps",
        max(float(np.max(np.abs(k0[k] - ki[k]))) for k in ("single", "pair")))
    ang = np.random.default_rng(1).uniform(0, 2 * math.pi, size=(3, 2))
    out = full_vectors(sp, E.run_circuit(p, ang, sp))
    Kall = overlap_matrix(reduced_states(out, 4, (0, 1, 2, 3)))
    add(f"{task}: sigma = all qubits gives |<psi_i|psi_j>|^2", float(np.max(np.abs(Kall - np.abs(full_in @ np.conj(full_in).T) ** 2))))
    kr = kernels(out, 4)
    add(f"{task}: every single qubit / every pair gives the same matrix", max(kr["single_dev"], kr["pair_dev"]))
    y = d["y"][d["split"] == "TRAIN"].astype(float)
    obs, L, seed = "trained", 3, [4, 0, 3, 0, 1]
    ref = E.variance(p, y, L, obs, sp, np.random.default_rng(seed))["var_grad_first"]
    rng2 = np.random.default_rng(seed)
    g1 = []
    for angles in random_draws(L, obs, np.random.default_rng(seed)):
        rng2.uniform(0, 2 * math.pi, size=(L, 2)); ab = rng2.uniform(0, 2 * math.pi, size=2)
        g1.append(E.loss_and_grad(p, y, angles, ab, sp)[1][0, 0])
    add(f"{task}: random_draws reproduces var_grad_first of expA_circuits", abs(float(np.var(g1)) - ref))
    pur = [np.diag(kr[k]) for k in ("single", "pair")]
    ok = all(np.all(pu >= 1 / 2 ** (j + 1) - TOL) and np.all(pu <= 1 + TOL) for j, pu in enumerate(pur))
    add(f"{task}: 1/2^|sigma| <= purity <= 1", 0.0, ok)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"=== presheaf_build.py {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")
    if sys.argv[1] == "checks":
        res = checks()
        with open(OUT / "known_answer_checks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["check", "worst", "pass"]); w.writeheader(); w.writerows(res)
        for r in res:
            log(f"{'PASS' if r['pass'] else 'FAIL'}  {r['check']}  (worst {r['worst']:.1e})")
        log(f"known-answer checks: {sum(r['pass'] for r in res)} / {len(res)} pass")
    else:
        budget = float(sys.argv[3]) if len(sys.argv) > 3 else float("inf")
        log(f"{sys.argv[1]} {sys.argv[2]}: {run(sys.argv[2], sys.argv[1], budget)}")


if __name__ == "__main__":
    main()
