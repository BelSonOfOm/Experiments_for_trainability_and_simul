"""phi_qntk.py — Φ, the training dynamics of the algorithm on its inputs (11 Dec 2026; LAYER0/LOG.md, 11 Dec, items 2-3;
READINGS_LOCKED.md, "Changes of 11 Dec 2026").

WHAT. For one problem: K̄, the mean over DRAWS draws of the training's own initialisation (angles and observable weights
uniform on [0, 2 pi), as gpu_circuit.train_batch draws them; seed PHI_SEED, separate from the restarts' seeds) of the
quantum neural tangent kernel K_ij = sum_p d_p f(x_i) d_p f(x_j), p over every trainable parameter (the L x k angles
and the k weights of the trained observable; Liu, Tacchino, Glick, Jiang, Mezzacapo, PRX Quantum 3, 030323, 2022), on
the training inputs, at depth "at". Then four readings:
  phi_align   centred alignment of K̄ with y yᵀ (Cortes, Mohri, Rostamizadeh, JMLR 13, 795, 2012);
  phi_floor   |(I - K̄ K̄⁺) y|² / |y|²: the share of the labels along K̄'s null space, which the lazy-regime dynamics
              dr/dt = -(2 eta/N) K̄ r never moves (Liu et al. 2022; Liu et al., PRL 130, 150601, 2023);
  phi_logkappa  log(lambda_max / lambda_min) of K̄ on its range: the decay time of the slowest component at the largest
              stable rate is 2 kappa steps (Scala, Zoufal, Gerace, Tacchino, arXiv:2503.01966, 2025);
  phi_sf      structure-function coupling: max over beta > 0 of the Pearson correlation between the off-diagonal
              entries of exp(-beta Δ) and those of K̄ rescaled to unit diagonal, Δ the Connectome's Zhou Laplacian as
              zc_gap_agg builds it (Abdelnour, Voss, Raj, NeuroImage 90, 335, 2014, fitted with one global beta t).
A reading whose denominator is zero is None (undefined), not 0. Each reading also gets a grouped-jackknife standard
error over GROUPS groups of draws (delete-a-group jackknife; the draws are independent).
HOW. The Jacobian of every training output in one pass per draw: the adjoint loop of pipeline.Circuit.loss_and_grad
(Jones & Gacon 2020) with lambda = O phi (no residual weight) and no sum over the inputs, so that the residual-weighted
sum of its columns is loss_and_grad's gradient (a check below). On the GPU the same loop on gpu_circuit.TCircuit, the
draws batched along its slot axis C.
Run, from LAYER0/code:   python3 phi_qntk.py checks     (every line must say PASS)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DRAWS = 32
GROUPS = 8
PHI_SEED = 11
BETA_GRID = np.logspace(-3, 3, 25)


# ================================================================ the Jacobian of the training outputs
def jacobian_np(circ, psi0: np.ndarray, angles: np.ndarray, w: np.ndarray) -> np.ndarray:
    """WHAT: (P, B) with P = L*k + k: row (l, a) = d f(x_b) / d angles[l, a], then rows d f(x_b) / d w_a = <G_a>/m_a,
    for f = sum_a w_a <G_a>/m_a and the columns psi0 (dim, B). HOW: pipeline.Circuit.loss_and_grad's adjoint loop with
    lambda = O phi and the sum over inputs left out."""
    phi = circ.run(psi0, angles)
    outs = circ.outputs(phi)
    lam = circ.obs_apply(phi, w)
    L, k = angles.shape
    J = np.zeros((L, k, psi0.shape[1]))
    for l in range(L - 1, -1, -1):
        for a in range(k - 1, -1, -1):
            g = circ.gates[a]
            J[l, a] = 2.0 * np.imag(np.sum(np.conj(lam) * g.matvec(phi), axis=0))
            phi = g.apply(phi, -angles[l, a])
            lam = g.apply(lam, -angles[l, a])
    return np.concatenate([J.reshape(L * k, -1), outs], axis=0)


def jacobian_torch(tc, st, angles, w):
    """WHAT: the same on the card for C slots at once: (C, P, B) float64. st = tc.states(psi, C), angles (C, L, k), w (C, k)."""
    import torch
    phi = tc.run(st, angles)
    outs = tc.outputs(phi)
    lam = tc.obs_apply(phi, w)
    C, L, k = angles.shape
    J = torch.zeros((C, L, k, st.shape[2]), dtype=torch.float64, device=tc.dev)
    for l in range(L - 1, -1, -1):
        for a in range(k - 1, -1, -1):
            g = tc.gates[a]
            J[:, l, a, :] = 2.0 * torch.imag(torch.sum(torch.conj(lam) * g.matvec(phi), dim=0)).double()
            phi = g.apply(phi, -angles[:, l, a])
            lam = g.apply(lam, -angles[:, l, a])
    return torch.cat([J.reshape(C, L * k, -1), outs], dim=1)


def draws(L: int, k: int):
    """the DRAWS initial points: angles (L, k) then weights (k,), uniform on [0, 2 pi), as gpu_circuit.train_batch."""
    out = []
    for c in range(DRAWS):
        rng = np.random.default_rng([PHI_SEED, c])
        out.append((rng.uniform(0, 2 * math.pi, size=(L, k)), rng.uniform(0, 2 * math.pi, size=k)))
    return out


def qntk_groups(circ, psi_tr: np.ndarray, L: int, tc=None) -> np.ndarray:
    """WHAT: (GROUPS, N, N), the sum of K over the draws of each group (draw c in group c * GROUPS // DRAWS).
    On the card when tc is given (gpu_circuit.TCircuit), batched by memory as gpu_circuit's other steps."""
    N, k = psi_tr.shape[1], circ.k
    G = np.zeros((GROUPS, N, N))
    dr = draws(L, k)
    if tc is None:
        for c, (a, w) in enumerate(dr):
            J = jacobian_np(circ, psi_tr, a, w)
            G[c * GROUPS // DRAWS] += J.T @ J
        return G
    import torch
    import gpu_circuit as GC
    for s, e in GC._chunks(DRAWS, N, tc.n, tc.itemsize):
        ang = torch.as_tensor(np.array([dr[c][0] for c in range(s, e)]), device=tc.dev)
        ww = torch.as_tensor(np.array([dr[c][1] for c in range(s, e)]), device=tc.dev)
        J = jacobian_torch(tc, tc.states(psi_tr, e - s), ang, ww)
        for i, c in enumerate(range(s, e)):
            G[c * GROUPS // DRAWS] += torch.einsum("pb,pe->be", J[i], J[i]).cpu().numpy()
        del J
    return G


def qntk_groups_vp(circ, psi_tr: np.ndarray, y_tr: np.ndarray, L: int, tc=None, seed: int = PHI_SEED) -> np.ndarray:
    """18 Dec 2026 (audit, Charbel's choice): the tangent kernel of the training actually run, in which the readout is
    solved at every step (readout_vp.py) and only the angles move. For each of the DRAWS draws of the angles (uniform on
    [0, 2 pi), generator [seed, c]): the readout w solved from the training data at those angles (readout_vp.readout,
    ridge 0), then K = J^T J with J the Jacobian of the training outputs with respect to the angles only (the rows of
    jacobian_np / jacobian_torch for the angles; the readout is not a parameter that the gradient moves).
    RETURNS (GROUPS, N, N), as qntk_groups."""
    import readout_vp as V
    N, k = psi_tr.shape[1], circ.k
    G = np.zeros((GROUPS, N, N))
    angs = [np.random.default_rng([seed, c]).uniform(0, 2 * math.pi, size=(L, k)) for c in range(DRAWS)]
    if tc is None:
        for c, a in enumerate(angs):
            w = V.readout(circ.outputs(circ.run(psi_tr, a)), y_tr)
            J = jacobian_np(circ, psi_tr, a, w)[: L * k]
            G[c * GROUPS // DRAWS] += J.T @ J
        return G
    import torch
    import gpu_circuit as GC
    y = torch.as_tensor(y_tr, dtype=torch.float64, device=tc.dev)
    for s, e in GC._chunks(DRAWS, N, tc.n, tc.itemsize):
        ang = torch.as_tensor(np.array(angs[s:e]), device=tc.dev)
        st = tc.states(psi_tr, e - s)
        ww = V.readout_t(tc.outputs(tc.run(st, ang)).double(), y)
        J = jacobian_torch(tc, st, ang, ww)[:, : L * k, :]
        for i, c in enumerate(range(s, e)):
            G[c * GROUPS // DRAWS] += torch.einsum("pb,pe->be", J[i], J[i]).cpu().numpy()
        del J
    return G


# ================================================================ the four readings
def _alignment(K, y):
    N = len(y)
    C = np.eye(N) - 1.0 / N
    Kc, Yc = C @ K @ C, C @ np.outer(y, y) @ C
    nk, ny = np.linalg.norm(Kc), np.linalg.norm(Yc)
    if nk <= 1e-12 * np.linalg.norm(K) or ny <= 1e-12 * float(y @ y):     # a centred form that is zero
        return None
    return float(np.sum(Kc * Yc) / (nk * ny))


def _spectral(K, y):
    ev, U = np.linalg.eigh((K + K.T) / 2)
    if ev[-1] <= 0:
        return None, None
    keep = ev > np.finfo(float).eps * len(y) * ev[-1]
    yy = float(y @ y)
    proj = U[:, keep].T @ y
    floor = None if yy <= 0 else float(max(0.0, yy - proj @ proj) / yy)
    return floor, float(math.log(ev[keep][-1] / ev[keep][0]))


def _sf(K, Lap):
    """max over beta of corr(offdiag exp(-beta Lap), offdiag K rescaled to unit diagonal); grid then ternary refinement."""
    d = np.sqrt(np.clip(np.diag(K), 0, None))
    if Lap is None or np.any(d <= 0):
        return None, None
    Kn = K / np.outer(d, d)
    iu = np.triu_indices(len(d), 1)
    kv = Kn[iu]
    if len(kv) < 2 or np.std(kv) == 0:
        return None, None
    lam, U = np.linalg.eigh((Lap + Lap.T) / 2)

    def corr(lb):
        E = (U * np.exp(-math.exp(lb) * lam)) @ U.T
        ev = E[iu]
        return -2.0 if np.std(ev) == 0 else float(np.corrcoef(ev, kv)[0, 1])
    lg = np.log(BETA_GRID)
    vals = [corr(x) for x in lg]
    j = int(np.argmax(vals))
    lo, hi = lg[max(j - 1, 0)], lg[min(j + 1, len(lg) - 1)]
    for _ in range(20):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if corr(m1) < corr(m2):
            lo = m1
        else:
            hi = m2
    best = max(vals[j], corr((lo + hi) / 2))
    return (None, None) if best <= -1.5 else (best, float(math.exp((lo + hi) / 2)))


def readings(K, y, Lap=None) -> dict:
    al = _alignment(K, y)
    fl, lk = _spectral(K, y)
    sf, beta = _sf(K, Lap)
    return {"phi_align": al, "phi_floor": fl, "phi_logkappa": lk, "phi_sf": sf, "phi_sf_beta": beta}


def _sf_at(K, Lap, beta):
    """the structure-function correlation at a given beta (for the jackknife, beta fixed at the full-data optimum)."""
    d = np.sqrt(np.clip(np.diag(K), 0, None))
    if Lap is None or beta is None or np.any(d <= 0):
        return None
    iu = np.triu_indices(len(d), 1)
    kv = (K / np.outer(d, d))[iu]
    lam, U = np.linalg.eigh((Lap + Lap.T) / 2)
    ev = ((U * np.exp(-beta * lam)) @ U.T)[iu]
    return None if np.std(ev) == 0 or np.std(kv) == 0 else float(np.corrcoef(ev, kv)[0, 1])


def readings_with_se(Gsum: np.ndarray, y, Lap=None) -> dict:
    """the readings of K̄ = (sum of the groups)/DRAWS and their grouped-jackknife standard errors (phi_sf's with beta
    held at its full-data value, so that the jackknife costs one evaluation per group)."""
    G = len(Gsum)
    tot = Gsum.sum(axis=0)
    r = readings(tot / DRAWS, y, Lap)
    per = DRAWS // G
    loo = []
    for g in range(G):
        Kg = (tot - Gsum[g]) / (DRAWS - per)
        fl, lk = _spectral(Kg, y)
        loo.append({"phi_align": _alignment(Kg, y), "phi_floor": fl, "phi_logkappa": lk,
                    "phi_sf": _sf_at(Kg, Lap, r["phi_sf_beta"])})
    for key in ("phi_align", "phi_floor", "phi_logkappa", "phi_sf"):
        v = [o[key] for o in loo]
        if r[key] is None or any(x is None for x in v):
            r[key + "_se"] = None
        else:
            v = np.array(v)
            r[key + "_se"] = float(math.sqrt((G - 1) / G * np.sum((v - v.mean()) ** 2)))
    return r


# ================================================================ checks
def checks(log=print) -> list:
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok)})
        log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    rng = np.random.default_rng(0)
    # readings, known answers (numpy only)
    N = 12
    y = rng.choice([-1.0, 1.0], size=N)
    yc = y - y.mean()
    add("alignment of yyᵀ with itself = 1", abs(_alignment(np.outer(y, y), y) - 1) < 1e-12)
    add("floor = 0 when y lies in the range (K = I)", abs(_spectral(np.eye(N), y)[0]) < 1e-12)
    add("log kappa = 0 for K = I", abs(_spectral(np.eye(N), y)[1]) < 1e-12)
    Q, _ = np.linalg.qr(np.column_stack([yc / np.linalg.norm(yc), rng.normal(size=(N, N - 1))]))
    Kperp = Q[:, 1:] @ np.diag(rng.uniform(1, 2, N - 1)) @ Q[:, 1:].T
    add("floor = 1 when y is K's null space (centred y)", abs(_spectral(Kperp, yc)[0] - 1) < 1e-10)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, (i + 1) % N] = A[(i + 1) % N, i] = 1
    Lap = np.eye(N) - A / 2                                  # normalised Laplacian of the cycle (vertex-transitive)
    lam, U = np.linalg.eigh(Lap)
    K0 = (U * np.exp(-0.7 * lam)) @ U.T                      # constant diagonal, so rescaling is a scalar
    sf, beta = _sf(K0, Lap)
    add("structure-function = 1 at beta = 0.7 when K = exp(-0.7 Δ) on a cycle", abs(sf - 1) < 1e-9 and abs(beta - 0.7) < 1e-3,
        f"corr {sf:.12f}, beta {beta:.5f}")
    add("undefined, not 0: alignment of a constant K", _alignment(np.ones((N, N)), y) is None)
    Gs = np.array([np.eye(N) * (1 + 0.01 * g) for g in range(GROUPS)])
    r = readings_with_se(Gs * DRAWS / GROUPS, y, Lap)
    add("jackknife: K̄ = mean of the groups, se of log kappa = 0 for scaled identities",
        abs(r["phi_logkappa"]) < 1e-12 and r["phi_logkappa_se"] < 1e-12)
    try:
        import pipeline as P
        import gpu_circuit as GC
        import law_bounds as LB
    except ImportError as e:                                  # the Jacobian checks need the pipeline
        add("pipeline importable for the Jacobian checks", False, str(e))
        return res
    for n in (4, 6):
        gens, psi, y, rng = GC._random_case(n, 5, n)
        circ = P.Circuit(gens, n)
        L, k = 2, circ.k
        ang = rng.uniform(0, 2 * math.pi, size=(L, k))
        w = rng.uniform(0, 2 * math.pi, size=k)
        J = jacobian_np(circ, psi, ang, w)
        h, worst = 1e-6, 0.0
        for p in range(L * k):
            e = np.zeros(L * k)
            e[p] = h
            fp = w @ circ.outputs(circ.run(psi, ang + e.reshape(L, k)))
            fm = w @ circ.outputs(circ.run(psi, ang - e.reshape(L, k)))
            worst = max(worst, np.abs((fp - fm) / (2 * h) - J[p]).max())
        add(f"n={n} Jacobian rows = central finite differences", worst < 1e-6, f"worst {worst:.1e}")
        loss, g, gw, f = circ.loss_and_grad(psi, y, ang, w)
        rr = 2.0 * (f - y) / len(y)
        worst = max(np.abs(J[:L * k] @ rr - g.ravel()).max(), np.abs(J[L * k:] @ rr - gw).max())
        add(f"n={n} residual-weighted Jacobian = loss_and_grad's gradient", worst < 1e-10, f"worst {worst:.1e}")
    # range(K) inside range(K_g) (LOG.md 11 Dec, item 2), on a case where the Lie basis closes
    gens, psi, y, rng = GC._random_case(4, 40, 21)
    gens = gens[:2]                                          # ZZ and X sums only: a small 𝔤, so rank K_g < N
    circ = P.Circuit(gens, 4)
    lb = P.lie_basis(gens)
    Cg, names, _ = LB.lie_coords(lb["basis"])
    V = LB.v_vectors(psi, 4, Cg, names)
    Kg = V @ V.T
    J = jacobian_np(circ, psi, rng.uniform(0, 2 * math.pi, size=(3, circ.k)), rng.uniform(0, 2 * math.pi, size=circ.k))
    K = J.T @ J
    ev, Ug = np.linalg.eigh(Kg)
    Ur = Ug[:, ev > 1e-10 * ev[-1]]
    out = K - Ur @ (Ur.T @ K)
    add("range(K) inside range(K_g) (dim g = %d, rank K_g = %d)" % (len(lb["basis"]), Ur.shape[1]),
        lb["finished"] and Ur.shape[1] < len(psi[0]) and np.abs(out).max() < 1e-9 * np.abs(K).max(),
        f"worst {np.abs(out).max():.1e}")
    try:
        import torch
        dev = GC.device()
        gens, psi, y, rng = GC._random_case(6, 7, 3)
        circ = P.Circuit(gens, 6)
        tc = GC.TCircuit(circ, dev, double=True)
        ang = rng.uniform(0, 2 * math.pi, size=(2, 3, circ.k))
        w = rng.uniform(0, 2 * math.pi, size=(2, circ.k))
        Jt = jacobian_torch(tc, tc.states(psi, 2), torch.as_tensor(ang, device=dev), torch.as_tensor(w, device=dev))
        worst = max(np.abs(Jt[c].cpu().numpy() - jacobian_np(circ, psi, ang[c], w[c])).max() for c in range(2))
        add(f"card Jacobian = numpy Jacobian (n=6, 2 slots, {dev})", worst < 1e-10, f"worst {worst:.1e}")
        Gt = qntk_groups(circ, psi, 2, tc)
        Gn = qntk_groups(circ, psi, 2, None)
        add("card K groups = numpy K groups (32 draws)", np.abs(Gt - Gn).max() < 1e-8 * np.abs(Gn).max(),
            f"worst {np.abs(Gt - Gn).max():.1e}")
    except ImportError:
        add("torch present for the card checks", False, "no torch")
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        t0 = time.time()
        r = checks()
        print(f"{sum(x['pass'] for x in r)}/{len(r)} checks passed in {time.time() - t0:.1f} s")
        sys.exit(0 if all(x["pass"] for x in r) else 1)
    print(__doc__)
