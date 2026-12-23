"""readout_vp.py — training of the trained observable with its readout solved exactly (18 Dec 2026, audit fix F1).

WHY. The trained observable is f(x) = sum_a w_a <G_a>/m_a (pipeline.Circuit.outputs). Until 18 Dec its weights w were
drawn uniformly on [0, 2 pi), as the angles are, and moved by Adam at rate 1e-3 for 500 steps: each weight can move by
about 0.5 in all, so the readout stayed a large random positive vector (audit, 18 Dec: on Cho2017 n = 4 the stored best
training losses were 1.46 to 5.81, against 0.89 to 0.96 with the least-squares weights at the same angles). The loss is
linear in w, so for fixed angles the best w is a linear least-squares problem. Solving it exactly at every step and
training only the angles is variable projection (Golub & Pereyra, SIAM J. Numer. Anal. 10, 413, 1973; review: O'Leary &
Rust, Comput. Optim. Appl. 54, 579, 2013). The angles keep experiment A's Adam (LR, BETA1, BETA2, EPS, STEPS) and their
initialisation, uniform on [0, 2 pi), drawn first from the same generator as before, so the initial angles are unchanged.

WHAT.
  readout(outs, y, ridge)        the w minimising sum_b (w . outs[:, b] - y_b)^2 + ridge |w|^2 (numpy, outs (k, B)).
  loss_and_grad_vp(circ, ...)    loss, d loss / d angles at the solved w, the solved w, f. By the envelope theorem the
                                 derivative of min_w [mean (f - y)^2 + (ridge/N) |w|^2] with respect to an angle is the
                                 partial derivative at the minimising w (the penalty does not depend on the angles), which
                                 is pipeline.Circuit.loss_and_grad's adjoint loop run with that w.
  train_vp(circ, ...)            one restart; returns the keys of dataset_run.train and the angles at CHECKPOINTS.
  loss_and_grad_vp_t / train_vp_batch    the same on the card (gpu_circuit.TCircuit), C restarts at once.
  cv_select(...)                 the circuit's two hyperparameters chosen as the classical kernel ridge's are, by 5-fold
                                 cross-validation on the training set only (Bowles, Ahmed & Schuld, arXiv:2403.07059, 2024):
                                 the number of steps (early stopping) among CHECKPOINTS and the readout ridge on kernel
                                 ridge's own grid (dataset_run.kernel_ridge) plus 0. One training per fold gives every
                                 checkpoint; the readout of each (step, ridge) is solved on the fold's training part.
Usage: python3 readout_vp.py checks      known answers (numpy; the card checks need torch and run on the PPTI)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# experiment A's Adam settings (expA_circuits.py, lines 42-43), copied: importing expA_circuits pulls in
# layer0_concentration and COURSEWORK/TME4/analysis_common, which the PPTI machines do not have (checks failed 18 Dec 17:53)
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
STEPS = 500

RIDGE_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)          # 0 plus dataset_run.kernel_ridge's alpha grid
CHECKPOINTS = (0, 25, 50, 100, 200, 300, 400, 500)        # steps at which the angles are kept for the CV
FOLDS = 5


# ================================================================ numpy
def readout(outs: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """WHAT: w = argmin sum_b (w . outs[:, b] - y_b)^2 + ridge |w|^2, outs of shape (k, B).
    HOW: ridge = 0: numpy's least squares (the minimum-norm solution when the outputs are linearly dependent);
    ridge > 0: the normal equations (outs outs^T + ridge I) w = outs y."""
    if ridge == 0.0:
        return np.linalg.lstsq(outs.T, y, rcond=None)[0]
    k = outs.shape[0]
    return np.linalg.solve(outs @ outs.T + ridge * np.eye(k), outs @ y)


def loss_and_grad_vp(circ, psi0: np.ndarray, y: np.ndarray, angles: np.ndarray, ridge: float = 0.0) -> tuple:
    """WHAT: (loss, d loss/d angles (L, k), w, f) with w solved by readout() at these angles; loss = mean (f - y)^2.
    HOW: one forward pass, the solve, then pipeline.Circuit.loss_and_grad's adjoint loop with that w."""
    phi = circ.run(psi0, angles)
    outs = circ.outputs(phi)
    w = readout(outs, y, ridge)
    f = w @ outs
    N = len(y)
    r = 2.0 * (f - y) / N
    loss = float(np.mean((f - y) ** 2))
    lam = r[None, :] * circ.obs_apply(phi, w)
    grad = np.zeros_like(angles, dtype=float)
    for l in range(len(angles) - 1, -1, -1):
        for a in range(circ.k - 1, -1, -1):
            g = circ.gates[a]
            grad[l, a] = 2.0 * np.imag(np.sum(np.conj(lam) * g.matvec(phi)))
            phi = g.apply(phi, -angles[l, a])
            lam = g.apply(lam, -angles[l, a])
    return loss, grad, w, f


def adam_step(ang, m, v, g, t):
    m = BETA1 * m + (1 - BETA1) * g
    v = BETA2 * v + (1 - BETA2) * g ** 2
    return ang - LR * (m / (1 - BETA1 ** t)) / (np.sqrt(v / (1 - BETA2 ** t)) + EPS), m, v


def train_vp(circ, psi_tr, y_tr, psi_te, y_te, L: int, rng, steps: int = STEPS, checkpoints=CHECKPOINTS) -> dict:
    """WHAT: one restart of the trained observable: Adam on the angles, readout solved at every step (ridge 0).
    RETURNS the keys of dataset_run.train (final_loss, test_loss, t90, rate, curve, angles, w, train_acc, test_acc)
    and "ckpt": {step: angles} at the checkpoints."""
    from expA_compare import convergence
    ang = rng.uniform(0, 2 * math.pi, size=(L, circ.k))         # the same first draw as dataset_run.train
    m, v = np.zeros_like(ang), np.zeros_like(ang)
    ckpt = {0: ang.copy()} if 0 in checkpoints else {}
    curve = []
    for t in range(1, steps + 1):
        loss, g, _, _ = loss_and_grad_vp(circ, psi_tr, y_tr, ang)
        curve.append(loss)
        ang, m, v = adam_step(ang, m, v, g, t)
        if t in checkpoints:
            ckpt[t] = ang.copy()
    final, _, w, f_tr = loss_and_grad_vp(circ, psi_tr, y_tr, ang)
    curve.append(final)
    f_te = w @ circ.outputs(circ.run(psi_te, ang))
    t90, rate = convergence(curve)
    out = {"final_loss": float(final), "test_loss": float(np.mean((f_te - y_te) ** 2)), "t90": t90, "rate": rate,
           "curve": np.array(curve), "angles": ang, "w": w, "ckpt": ckpt}
    if set(np.unique(y_tr)) <= {-1.0, 1.0}:
        out["train_acc"] = float(np.mean(np.where(f_tr > 0, 1, -1) == y_tr))
        out["test_acc"] = float(np.mean(np.where(f_te > 0, 1, -1) == y_te))
    return out


def cv_select(fold_runs: list, circ_outputs, y_tr: np.ndarray, folds: list) -> dict:
    """WHAT: the (step, ridge) of least mean held-out MSE over the folds.
    INPUTS: fold_runs[f] = {step: angles} of the training on fold f's training part; circ_outputs(idx, angles) -> the
    outputs (k, len(idx)) of the training inputs idx at those angles; folds = [(train_idx, held_idx)].
    RETURNS {"step", "ridge", "cv_mse", "table": {(step, ridge): mean held-out MSE}}."""
    table = {}
    for (a, b), ck in zip(folds, fold_runs):
        for step, ang in ck.items():
            Oa, Ob = circ_outputs(a, ang), circ_outputs(b, ang)
            for rd in RIDGE_GRID:
                w = readout(Oa, y_tr[a], rd)
                table.setdefault((step, rd), []).append(float(np.mean((w @ Ob - y_tr[b]) ** 2)))
    mean = {key: float(np.mean(v)) for key, v in table.items()}
    best = min(mean, key=lambda key: (mean[key], -key[1], key[0]))   # ties: the larger ridge, then the earlier stop
    return {"step": best[0], "ridge": best[1], "cv_mse": mean[best], "table": {f"{s}|{r}": v for (s, r), v in mean.items()}}


def folds_of(N: int, seed: int = 0) -> list:
    """The 5 folds of the training set, as dataset_run.kernel_ridge's KFold(5, shuffle=True, random_state=0)."""
    from sklearn.model_selection import KFold
    return [(a, b) for a, b in KFold(FOLDS, shuffle=True, random_state=seed).split(np.arange(N))]


# ================================================================ torch (gpu_circuit.TCircuit)
def readout_t(outs, y, ridge: float = 0.0):
    """outs (C, k, B), y (B,): w (C, k). ridge 0: the pseudoinverse (minimum-norm least squares); else normal equations."""
    import torch
    A = outs.transpose(1, 2)                                     # (C, B, k)
    yy = y[None, :, None].expand(A.shape[0], -1, 1)
    if ridge == 0.0:
        return (torch.linalg.pinv(A) @ yy)[..., 0]
    k = outs.shape[1]
    lhs = outs @ A + ridge * torch.eye(k, dtype=outs.dtype, device=outs.device)[None]
    return torch.linalg.solve(lhs, outs @ yy)[..., 0]


def loss_and_grad_vp_t(tc, st, y, angles, ridge: float = 0.0):
    """The card form of loss_and_grad_vp for C slots: st = tc.states(psi, C), angles (C, L, k), y (B,) float64.
    Returns loss (C,), grad (C, L, k), w (C, k), f (C, B); the adjoint loop of gpu_circuit.TCircuit.loss_and_grad."""
    import torch
    phi = tc.run(st, angles)
    outs = tc.outputs(phi)
    w = readout_t(outs.double(), y, ridge).to(outs.dtype)
    f = torch.einsum("ck,ckb->cb", w, outs)
    N = y.shape[0]
    r = 2.0 * (f - y[None, :]) / N
    loss = torch.mean((f - y[None, :]) ** 2, dim=1)
    lam = r.to(tc.cdtype)[None, :, :] * tc.obs_apply(phi, w)
    grad = torch.zeros(angles.shape, dtype=torch.float64, device=tc.dev)
    for l in range(angles.shape[1] - 1, -1, -1):
        for a in range(tc.k - 1, -1, -1):
            g = tc.gates[a]
            grad[:, l, a] = 2.0 * torch.imag(torch.sum(torch.conj(lam) * g.matvec(phi), dim=(0, 2))).double()
            phi = g.apply(phi, -angles[:, l, a])
            lam = g.apply(lam, -angles[:, l, a])
    return loss, grad, w, f


def train_vp_batch(tc, psi_tr, y_tr, psi_te, y_te, L: int, rngs: list, steps: int = STEPS,
                   checkpoints=CHECKPOINTS) -> list:
    """train_vp for len(rngs) restarts at once on the card; the angles of restart c are drawn from rngs[c] first, as on
    the CPU. Returns one dict per restart with the keys of train_vp."""
    import torch
    import gpu_circuit as G
    from expA_compare import convergence
    k, dev = tc.k, tc.dev
    out = []
    for s, e in G._chunks(len(rngs), psi_tr.shape[1], tc.n, tc.itemsize):
        C = e - s
        ang = torch.as_tensor(np.array([rngs[c].uniform(0, 2 * math.pi, size=(L, k)) for c in range(s, e)]), device=dev)
        m, v = torch.zeros_like(ang), torch.zeros_like(ang)
        st = tc.states(psi_tr, C)
        y = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        ckpt = {0: ang.cpu().numpy().copy()} if 0 in checkpoints else {}
        curve = []
        for t in range(1, steps + 1):
            loss, g, _, _ = loss_and_grad_vp_t(tc, st, y, ang)
            curve.append(loss)
            m = BETA1 * m + (1 - BETA1) * g
            v = BETA2 * v + (1 - BETA2) * g ** 2
            ang = ang - LR * (m / (1 - BETA1 ** t)) / (torch.sqrt(v / (1 - BETA2 ** t)) + EPS)
            if t in checkpoints:
                ckpt[t] = ang.cpu().numpy().copy()
        final, _, w, f_tr = loss_and_grad_vp_t(tc, st, y, ang)
        curve.append(final)
        f_te = torch.einsum("ck,ckb->cb", w, tc.outputs(tc.run(tc.states(psi_te, C), ang)))
        curves = torch.stack(curve, dim=1).cpu().numpy()
        f_tr, f_te, angn, wn = f_tr.cpu().numpy(), f_te.cpu().numpy(), ang.cpu().numpy(), w.cpu().numpy()
        binary = set(np.unique(y_tr)) <= {-1.0, 1.0}
        for c in range(C):
            t90, rate = convergence(curves[c])
            o = {"final_loss": float(curves[c, -1]), "test_loss": float(np.mean((f_te[c] - y_te) ** 2)), "t90": t90,
                 "rate": rate, "curve": curves[c], "angles": angn[c], "w": wn[c],
                 "ckpt": {t_: a_[c] for t_, a_ in ckpt.items()}}
            if binary:
                o["train_acc"] = float(np.mean(np.where(f_tr[c] > 0, 1, -1) == y_tr))
                o["test_acc"] = float(np.mean(np.where(f_te[c] > 0, 1, -1) == y_te))
            out.append(o)
    return out


# ================================================================ known answers
def checks() -> bool:
    ok = True

    def add(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")

    rng = np.random.default_rng(3)
    O = rng.normal(size=(4, 30)); y = rng.choice([-1.0, 1.0], 30)
    w0 = readout(O, y)
    add("readout: least squares beats any perturbed w", all(np.sum((w0 @ O - y) ** 2) <= np.sum(((w0 + 1e-3 * rng.normal(size=4)) @ O - y) ** 2) for _ in range(20)))
    w1 = readout(O, y, 0.5)
    add("readout: ridge solution solves the normal equations", np.allclose((O @ O.T + 0.5 * np.eye(4)) @ w1, O @ y))
    Od = np.vstack([O, O[:1]])
    add("readout: dependent outputs give the minimum-norm solution, same fit", np.allclose(readout(Od, y) @ Od, w0 @ O))
    try:
        import pipeline as P
    except Exception as e:                                       # noqa: BLE001
        add("pipeline importable for the circuit checks", False, repr(e)[:80])
        return ok
    n = 3
    gens = [("ZZ", {"ZZI": 1.0, "IZZ": 1.0}), ("X", {"XII": 1.0, "IXI": 1.0, "IIX": 1.0}), ("XZ", {"XZI": 1.0})]
    circ = P.Circuit(gens, n)
    psi = np.exp(1j * rng.uniform(0, 2 * math.pi, size=(2 ** n, 12))) / math.sqrt(2 ** n)
    yy = rng.choice([-1.0, 1.0], 12)
    ang = rng.uniform(0, 2 * math.pi, size=(2, circ.k))
    for rd in (0.0, 0.1):
        _, g, _, _ = loss_and_grad_vp(circ, psi, yy, ang, rd)

        def red(a):                                              # the reduced objective min_w
            outs = circ.outputs(circ.run(psi, a))
            w = readout(outs, yy, rd)
            return float(np.mean((w @ outs - yy) ** 2) + rd * (w @ w) / len(yy))
        fd = np.zeros_like(ang)
        for idx in np.ndindex(ang.shape):
            e = np.zeros_like(ang); e[idx] = 1e-6
            fd[idx] = (red(ang + e) - red(ang - e)) / 2e-6
        add(f"gradient of the reduced objective = central differences (ridge {rd})", np.max(np.abs(g - fd)) < 1e-6,
            f"worst {np.max(np.abs(g - fd)):.1e}")
    w_fixed = rng.uniform(0, 2 * math.pi, size=circ.k)
    l_fixed = circ.loss_and_grad(psi, yy, ang, w_fixed)[0]
    l_vp = loss_and_grad_vp(circ, psi, yy, ang)[0]
    add("solved readout never worse than any fixed readout at the same angles", l_vp <= l_fixed + 1e-12, f"{l_vp:.3f} <= {l_fixed:.3f}")
    r1 = train_vp(circ, psi, yy, psi, yy, 2, np.random.default_rng([5, 1, 0, 0]), steps=40, checkpoints=(0, 20, 40))
    a_first = np.random.default_rng([5, 1, 0, 0]).uniform(0, 2 * math.pi, size=(2, circ.k))
    add("train_vp: initial angles are the same draw as before", np.allclose(r1["ckpt"][0], a_first))
    add("train_vp: training loss does not increase overall", r1["curve"][-1] <= r1["curve"][0] + 1e-12,
        f"{r1['curve'][0]:.3f} -> {r1['curve'][-1]:.3f}")
    fl = folds_of(12)
    add("folds: 5 disjoint held-out parts covering the training set", sorted(np.concatenate([b for _, b in fl]).tolist()) == list(range(12)))
    runs = [train_vp(circ, psi[:, a], yy[a], psi[:, b], yy[b], 2, np.random.default_rng([5, 1, 0, 0]), steps=20,
                     checkpoints=(0, 10, 20))["ckpt"] for a, b in fl]
    sel = cv_select(runs, lambda idx, an: circ.outputs(circ.run(psi[:, idx], an)), yy, fl)
    add("cv_select returns a checkpoint and a ridge of the grid", sel["step"] in (0, 10, 20) and sel["ridge"] in RIDGE_GRID,
        f"step {sel['step']}, ridge {sel['ridge']}, cv mse {sel['cv_mse']:.3f}")
    try:                                                         # the card form against numpy (PPTI)
        import gpu_circuit as G
        tc = G.TCircuit(circ, double=True)
    except Exception as e:                                       # noqa: BLE001
        print(f"SKIP  card checks (no torch form here: {repr(e)[:60]})")
        return ok
    import torch
    st = tc.states(psi, 1)
    yt = torch.as_tensor(yy, dtype=torch.float64, device=tc.dev)
    lt, gt, wt, _ = loss_and_grad_vp_t(tc, st, yt, torch.as_tensor(ang[None], device=tc.dev))
    ln, gn, wn, _ = loss_and_grad_vp(circ, psi, yy, ang)
    add("card loss, gradient and readout = numpy", abs(float(lt[0]) - ln) < 1e-9 and np.max(np.abs(gt[0].cpu().numpy() - gn)) < 1e-8
        and np.max(np.abs(wt[0].cpu().numpy() - wn)) < 1e-8, f"loss diff {abs(float(lt[0]) - ln):.1e}")
    rb = train_vp_batch(tc, psi, yy, psi, yy, 2, [np.random.default_rng([5, 1, 0, 0])], steps=40, checkpoints=(0, 20, 40))[0]
    add("card training = numpy training (40 steps)", abs(rb["final_loss"] - r1["final_loss"]) < 1e-8,
        f"{rb['final_loss']:.10f} vs {r1['final_loss']:.10f}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
