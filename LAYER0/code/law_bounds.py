"""The law beyond the gradient variance (LAYER0/LAWS.md, 21 Nov 2026).

WHAT: for one problem, the vectors v_i (each training state projected onto the circuit's Lie algebra), their Gram matrix
K_g (the pair couplings), and two lower bounds on the best training loss that depend only on K_g and the labels:
  - fixed observable O:   L_ball = min over |w| <= |O|_HS of (1/N) |V w - y|^2
  - trained observable:   L_OLS  = min over all w        of (1/N) |V w - y|^2 = (1/N) y^T (I - K_g K_g^+) y
WHY: f_theta(x) = Tr(rho(x) U^dag O U) and U^dag O U stays in the real span of the Lie algebra with the same Hilbert-Schmidt
norm, so f_theta(x) = <v(x), w(theta)> exactly (LAWS.md §1). Every value the circuit can reach is a linear model on v.

Usage:  python3 law_bounds.py checks            known-answer checks on three problems already in the 96 rows
        python3 law_bounds.py one "TASK"        the bounds of one problem against its stored best losses
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import pipeline as P

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
ROWS = Path(__file__).resolve().parent.parent / "results" / "dataset" / "rows"


def lie_coords(basis: list):
    """WHAT: the matrix C (dim g x strings) of the orthonormal Lie basis in Pauli coordinates, and the string names."""
    strings = sorted({key for b in basis for key in b})
    pos = {key: r for r, key in enumerate(strings)}
    C = np.zeros((len(basis), len(strings)))
    for j, b in enumerate(basis):
        for key, x in b.items():
            C[j, pos[key]] = x
    return C, ["".join("IXYZ"[c] for c in key) for key in strings], pos


def v_vectors(states: np.ndarray, n: int, C: np.ndarray, names: list) -> np.ndarray:
    """WHAT: V (N x dim g), row i = (Tr rho_i B_j)_j with B_j = sum_P C_jP P / sqrt(2^n) (Hilbert-Schmidt orthonormal).
    |v_i|^2 is Ragone et al.'s g-purity of rho_i (checked against pipeline.purities)."""
    return (C @ P.expectations(states, names)).T / math.sqrt(2 ** n)


def obs_coords(O: dict, n: int, C: np.ndarray, pos: dict) -> np.ndarray:
    """WHAT: the coordinates (Tr O B_j)_j of a Hermitian Pauli sum O lying in the span of the generators."""
    o = np.zeros(C.shape[1])
    for s, c in O.items():
        key = P.to_codes(s)
        if key in pos:
            o[pos[key]] = c
    return C @ o * math.sqrt(2 ** n)


def bounds(V: np.ndarray, y: np.ndarray, radius: float | None) -> float:
    """WHAT: min over w (with |w| <= radius, or free if radius is None) of (1/N)|V w - y|^2, exactly, from the SVD of V.
    HOW: the ridge path w(lam) = sum s_k beta_k/(s_k^2 + lam) u_k; if the free solution is too long, lam > 0 is set by
    bisection so that |w(lam)| = radius (the trust-region solution, Moré & Sorensen 1983)."""
    N = len(y)
    U, s, _ = np.linalg.svd(V, full_matrices=False)
    # 21 Dec 2026: numpy's machine-precision cut (matrix_rank, lstsq: max(N, d) eps s_max; Golub & Van Loan §5.4.1);
    # the cut 1e-10 s_max dropped real directions where the labels lie (PhonemeSpectra n = 11, LOG.md 21 Dec)
    keep = s > max(V.shape) * np.finfo(float).eps * s[0]
    U, s = U[:, keep], s[keep]
    beta = U.T @ y
    if radius is None or np.sum((beta / s) ** 2) <= radius ** 2:
        return float((y @ y - beta @ beta) / N)
    lo, hi = 0.0, float(s[0] ** 2 * (np.linalg.norm(beta) / radius) + 1.0)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if np.sum((s * beta / (s ** 2 + mid)) ** 2) > radius ** 2:
            lo = mid
        else:
            hi = mid
    fit = U @ (s ** 2 * beta / (s ** 2 + hi))
    return float(np.sum((fit - y) ** 2) / N)


def full_matrix(pauli: dict, n: int) -> np.ndarray:
    M = np.zeros((2 ** n, 2 ** n), complex)
    for s, c in pauli.items():
        T = np.array([[1.0 + 0j]])
        for ch in s:
            T = np.kron(T, PAULI[ch])
        M += c * T
    return M


def one(task: str, log=print) -> list:
    """WHAT: the identity check and the two bounds for one problem; returns [(label, ok, detail)]."""
    d = P.load_problem(task)
    n = d["n"]
    tr = np.flatnonzero(d["split"] == "TRAIN")
    st, y = P.encode(d, tr), d["y"][tr].astype(float)
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    basis = P.lie_basis(gens)["basis"]
    C, names, pos = lie_coords(basis)
    V = v_vectors(st, n, C, names)
    out = []
    pur = P.purities(basis, n, st, [])["states"]
    out.append(("|v_i|^2 = g-purity", np.max(np.abs((V ** 2).sum(1) - pur)) < 1e-12, None))
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):                                   # f = <v, w(theta)>, |w| = |O|_HS, at random angles and weights
        ang, wv = rng.uniform(0, 2 * math.pi, (3, circ.k)), rng.normal(size=circ.k)
        f = wv @ circ.outputs(circ.run(st, ang))
        Om = full_matrix(P.observable_pauli(gens, wv), n)
        Uc = circ.run(np.eye(2 ** n, dtype=complex), ang)
        W = Uc.conj().T @ Om @ Uc
        w = C @ np.array([np.trace(W @ full_matrix({s: 1.0}, n)).real for s in names]) / math.sqrt(2 ** n)
        worst = max(worst, np.max(np.abs(f - V @ w)), abs(np.linalg.norm(w) - np.linalg.norm(Om)))
    out.append(("f = <v, w(theta)> and |w| = |O|_HS", worst < 1e-10, worst))
    row = json.loads((ROWS / f"{task.replace(':', '_').replace(' ', '_')}.json").read_text())
    for name, wv in P.observables(circ.k).items():
        rad = None if wv is None else float(np.linalg.norm(obs_coords(P.observable_pauli(gens, wv), n, C, pos)))
        bd = bounds(V, y, rad)
        for lab in ("below", "at", "above"):
            best = row["behaviour"][f"{name}|{lab}"]["best_final_loss"]
            out.append((f"{name}|{lab} best >= bound", best >= bd - 1e-9, (best, bd)))
    for lbl, ok, det in out:
        log(f"  {'ok ' if ok else 'FAIL'} {lbl}  {det if det is not None else ''}")
    return out


def checks() -> bool:
    """Known-answer checks on three problems of the 96 already seen (one spin chain, one EEG, one SAT)."""
    ok = True
    for task in ("spin-generator-2:TFIM-open:n=4:h:near", "MOABB:Cho2017:n=4:subject 10 session 0",
                 "SAT-generator:SR:n=4:satisfiable"):
        print(task)
        ok &= all(r[1] for r in one(task))
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    one(sys.argv[2])
