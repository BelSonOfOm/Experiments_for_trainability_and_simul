"""gpu_circuit.py — training, variance runs and presheaf draws of dataset_run.py on a GPU (PyTorch), phase II.

WHAT THIS FILE DOES (GPU plan approved by Charbel on 2 Dec 2026, 09:39; LAYER0/LOG.md). The three steps of
dataset_run.py that make phase II expensive all apply the circuit to the training states (columns of a 2^n x N array):
  train      Adam on the angles (and the weights of the trained observable), gradients by the adjoint method
             (Jones & Gacon 2020), exactly as pipeline.Circuit.loss_and_grad and dataset_run.train;
  variance   STARTS random starts, one forward and backward pass each, as dataset_run.variance;
  presheaf   PRESHEAF_DRAWS forward passes at random angles, then K_sigma(i, j) = Tr(rho_i|sigma rho_j|sigma), as
             pipeline.presheaf_kernels.
HOW. The same arithmetic as pipeline.Gate, gate by gate: a diagonal generator is an elementwise phase; a generator made
of commuting Pauli strings is applied string by string, e^{-i t c P} = cos(t c) - i sin(t c) P, with P psi a bit flip
times a phase; a non-commuting generator is applied through its eigendecomposition, computed once in double precision
on the CPU (pipeline.Gate does the same up to 2^10 amplitudes and uses scipy's expm_multiply above; both give the same
exponential). What is new is only the batching: independent runs (restarts, observables of the same depth, random
starts, random-angle draws) become an extra axis C of the state array (2^n, C, N), each slot with its own angles
(vectorised simulation over parameters, as in TensorCircuit, Zhang et al., Quantum 7, 912, 2023).
The random numbers are drawn by the same numpy generators, with the same seeds and in the same order, as on the CPU,
so a run on the GPU starts where the CPU run starts. States are complex64 on the GPU unless DALAS_GPU_DOUBLE=1
(complex128); angles, Adam's moments and every reported number are float64. The known-answer checks of this file
compare it with pipeline.py in double precision.

Run, from LAYER0/code:   python3 gpu_circuit.py checks      (every line must say PASS; on a machine without a GPU the
                                                           checks run on the CPU through torch)
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                                    # noqa: E402
from expA_circuits import LR, BETA1, BETA2, EPS                         # noqa: E402  (experiment A's settings)
from expA_compare import convergence                                    # noqa: E402

DOUBLE = os.environ.get("DALAS_GPU_DOUBLE", "0") == "1"
DENSE_BUDGET_GB = float(os.environ.get("DALAS_GPU_DENSE_GB", 4.0))      # eigenvectors kept on the card, all gates
BUFFER_MB = float(os.environ.get("DALAS_GPU_BUFFER_MB", 512))          # one state array (2^n x C x N) at most this
                                                                        # size; a step holds about six such arrays


def device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


class NoGPUForm(Exception):
    """A generator whose eigenvectors exceed DALAS_GPU_DENSE_GB: the problem's step stays on the CPU."""


# ================================================================ gates
class TGate:
    """One pipeline.Gate on the GPU. Arrays of states have shape (2^n, C, B); theta has shape (C,) (one angle per slot)."""

    def __init__(self, g: P.Gate, dev, cdtype):
        self.n, self.m, self.kind = g.n, g.m, g.kind
        self.dev, self.cdtype = dev, cdtype
        if g.kind == "diag":
            self.diag = torch.as_tensor(g.diag, dtype=torch.float64, device=dev)
            return
        self.coef = [float(c) for c in g.coef]
        self.flips = list(g.flips)
        self.phs = [torch.as_tensor(ph[:, 0], dtype=cdtype, device=dev) for ph in g.phs]
        if g.kind == "commuting":
            return
        if g.kind == "dense":
            w, V = g.w, g.V
        else:                                               # "sparse": eigendecomposition once, double precision
            w, V = np.linalg.eigh(P.pauli_sparse(g.pauli, g.n).toarray())
        self.kind = "dense"
        self.w = torch.as_tensor(w, dtype=torch.float64, device=dev)
        self.V = torch.as_tensor(V, dtype=cdtype, device=dev)
        self.Vh = self.V.conj().T.contiguous()

    def nbytes(self) -> int:
        return 2 * self.V.numel() * self.V.element_size() if self.kind == "dense" else 0

    def _flip(self, psi, axes):
        if not axes:
            return psi.clone()
        sh = psi.shape
        return torch.flip(psi.reshape((2,) * self.n + sh[1:]), dims=axes).reshape(sh)

    def matvec(self, psi):
        """G psi."""
        if self.kind == "diag":
            return self.diag.to(self.cdtype)[:, None, None] * psi
        out = torch.zeros_like(psi)
        for c, axes, ph in zip(self.coef, self.flips, self.phs):
            out += (c * ph)[:, None, None] * self._flip(psi, axes)
        return out

    def apply(self, psi, theta):
        """e^{-i theta G} psi, theta of shape (C,) float64."""
        if self.kind == "diag":
            return torch.exp(-1j * self.diag[:, None] * theta[None, :]).to(self.cdtype)[:, :, None] * psi
        if self.kind == "commuting":
            psi = psi.clone()
            for c, axes, ph in zip(self.coef, self.flips, self.phs):
                co = torch.cos(theta * c).to(self.cdtype)[None, :, None]
                si = (-1j * torch.sin(theta * c)).to(self.cdtype)[None, :, None]
                tmp = self._flip(psi, axes) * ph[:, None, None] * si
                psi = psi * co + tmp
            return psi
        d, C, B = psi.shape
        x = (self.Vh @ psi.reshape(d, C * B)).reshape(d, C, B)
        x = x * torch.exp(-1j * self.w[:, None] * theta[None, :]).to(self.cdtype)[:, :, None]
        return (self.V @ x.reshape(d, C * B)).reshape(d, C, B)


class TCircuit:
    """pipeline.Circuit on the GPU: L rounds, round l applies e^{-i angles[c, l, a] G_a} for a = 0..k-1."""

    def __init__(self, circ: P.Circuit, dev=None, double: bool = DOUBLE):
        self.dev = dev or device()
        self.cdtype = torch.complex128 if double else torch.complex64
        self.itemsize = 16 if double else 8
        self.n, self.k = circ.n, circ.k
        dense_bytes = 0
        self.gates = []
        for g in circ.gates:
            if g.kind == "sparse":
                dense_bytes += 2 * (2 ** g.n) ** 2 * (16 if double else 8)
                if dense_bytes > DENSE_BUDGET_GB * 2 ** 30:
                    raise NoGPUForm(f"eigenvectors above {DENSE_BUDGET_GB} GB")
            self.gates.append(TGate(g, self.dev, self.cdtype))

    def states(self, psi_np: np.ndarray, C: int):
        """(2^n, B) numpy columns -> (2^n, C, B) on the device, the same states in every slot."""
        t = torch.as_tensor(psi_np, dtype=self.cdtype, device=self.dev)
        return t[:, None, :].expand(-1, C, -1).contiguous()

    def run(self, psi, angles):
        """angles: (C, L, k) float64 tensor."""
        for l in range(angles.shape[1]):
            for a, g in enumerate(self.gates):
                psi = g.apply(psi, angles[:, l, a])
        return psi

    def outputs(self, psi):
        """(C, k, B) float64: <G_a>/m_a for every slot, generator and column."""
        return torch.stack([torch.real(torch.sum(torch.conj(psi) * g.matvec(psi), dim=0)).double() / g.m
                            for g in self.gates], dim=1)

    def obs_apply(self, psi, w):
        """O psi with O = sum_a w[c, a] G_a / m_a, w of shape (C, k)."""
        out = torch.zeros_like(psi)
        for a, g in enumerate(self.gates):
            out += (w[:, a] / g.m).to(self.cdtype)[None, :, None] * g.matvec(psi)
        return out

    def loss_and_grad(self, psi0, y, angles, w):
        """Per slot c: L_c = mean (f - y)^2, f = sum_a w[c, a] <G_a>/m_a; returns L (C,), dL/dangles (C, L, k),
        dL/dw (C, k), f (C, B). Adjoint method as pipeline.Circuit.loss_and_grad."""
        phi = self.run(psi0, angles)
        outs = self.outputs(phi)
        f = torch.einsum("ck,ckb->cb", w, outs)
        N = y.shape[0]
        r = 2.0 * (f - y[None, :]) / N
        loss = torch.mean((f - y[None, :]) ** 2, dim=1)
        lam = r.to(self.cdtype)[None, :, :] * self.obs_apply(phi, w)
        g_w = torch.einsum("ckb,cb->ck", outs, r)
        grad = torch.zeros(angles.shape, dtype=torch.float64, device=self.dev)
        for l in range(angles.shape[1] - 1, -1, -1):
            for a in range(self.k - 1, -1, -1):
                g = self.gates[a]
                grad[:, l, a] = 2.0 * torch.imag(torch.sum(torch.conj(lam) * g.matvec(phi), dim=(0, 2))).double()
                phi = g.apply(phi, -angles[:, l, a])
                lam = g.apply(lam, -angles[:, l, a])
        return loss, grad, g_w, f


# ================================================================ the three steps
def _chunks(C: int, B: int, n: int, itemsize: int):
    cols = max(1, int(BUFFER_MB * 2 ** 20 // (2 ** n * itemsize)))
    per = max(1, cols // max(B, 1))
    return [(s, min(C, s + per)) for s in range(0, C, per)]


def train_batch(tc: TCircuit, psi_tr, y_tr, psi_te, y_te, L: int, configs: list, steps: int) -> list:
    """dataset_run.train for several runs at once. configs: list of (w_fixed or None, numpy Generator); the generator
    draws the initial angles (L, k) then, for a trained observable, the initial weights (k,), as on the CPU.
    Returns one dict per config with the keys of dataset_run.train."""
    k, dev = tc.k, tc.dev
    out = []
    for s, e in _chunks(len(configs), psi_tr.shape[1], tc.n, tc.itemsize):
        cf = configs[s:e]
        C = len(cf)
        a0, w0, trained = [], [], []
        for wf, rng in cf:
            a0.append(rng.uniform(0, 2 * math.pi, size=(L, k)))
            w0.append(rng.uniform(0, 2 * math.pi, size=k) if wf is None else np.array(wf, float))
            trained.append(wf is None)
        params = [torch.as_tensor(np.array(a0), device=dev), torch.as_tensor(np.array(w0), device=dev)]
        wmask = torch.as_tensor(np.array(trained, float), device=dev)[:, None]
        m = [torch.zeros_like(q) for q in params]
        v = [torch.zeros_like(q) for q in params]
        st = tc.states(psi_tr, C)
        y = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        curve = []
        for t in range(1, steps + 1):
            loss, g, gw, _ = tc.loss_and_grad(st, y, params[0], params[1])
            curve.append(loss)
            grads = [g, gw * wmask]
            for j in range(2):
                m[j] = BETA1 * m[j] + (1 - BETA1) * grads[j]
                v[j] = BETA2 * v[j] + (1 - BETA2) * grads[j] ** 2
                params[j] = params[j] - LR * (m[j] / (1 - BETA1 ** t)) / (torch.sqrt(v[j] / (1 - BETA2 ** t)) + EPS)
        final, _, _, f_tr = tc.loss_and_grad(st, y, params[0], params[1])
        curve.append(final)
        f_te = torch.einsum("ck,ckb->cb", params[1], tc.outputs(tc.run(tc.states(psi_te, C), params[0])))
        curves = torch.stack(curve, dim=1).cpu().numpy()
        f_tr, f_te = f_tr.cpu().numpy(), f_te.cpu().numpy()
        ang, ww = params[0].cpu().numpy(), params[1].cpu().numpy()
        binary = set(np.unique(y_tr)) <= {-1.0, 1.0}
        for c in range(C):
            t90, rate = convergence(curves[c])
            o = {"final_loss": float(curves[c, -1]), "test_loss": float(np.mean((f_te[c] - y_te) ** 2)), "t90": t90,
                 "rate": rate, "curve": curves[c], "angles": ang[c], "w": ww[c]}
            if binary:
                o["train_acc"] = float(np.mean(np.where(f_tr[c] > 0, 1, -1) == y_tr))
                o["test_acc"] = float(np.mean(np.where(f_te[c] > 0, 1, -1) == y_te))
            out.append(o)
    return out


def variance_batch(tc: TCircuit, psi_tr, y_tr, L: int, w_fixed, rng, starts: int) -> dict:
    """dataset_run.variance: over `starts` random starts drawn in the CPU order (angles, then weights if trained)."""
    k, dev = tc.k, tc.dev
    a0, w0 = [], []
    for _ in range(starts):
        a0.append(rng.uniform(0, 2 * math.pi, size=(L, k)))
        w0.append(rng.uniform(0, 2 * math.pi, size=k) if w_fixed is None else np.array(w_fixed, float))
    y = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
    g1, F = [], []
    for s, e in _chunks(starts, psi_tr.shape[1], tc.n, tc.itemsize):
        ang = torch.as_tensor(np.array(a0[s:e]), device=dev)
        w = torch.as_tensor(np.array(w0[s:e]), device=dev)
        _, g, _, f = tc.loss_and_grad(tc.states(psi_tr, e - s), y, ang, w)
        g1.append(g[:, 0, 0].cpu().numpy())
        F.append(f.cpu().numpy())
    g1, F = np.concatenate(g1), np.concatenate(F)
    return {"var_grad_first": float(np.var(g1)), "mean_var_f": float(np.mean(np.var(F, axis=0)))}


def _kernel_sum(psi, n: int, sigma: tuple):
    """sum over slots c of K_c(i, j) = Tr(rho_ci|sigma rho_cj|sigma), psi of shape (2^n, C, B); float64 (B, B).
    The same two forms as pipeline.overlap_kernel: reduced states when |sigma| <= n/2, else M_i^dag M_j."""
    d, C, B = psi.shape
    s = len(sigma)
    x = psi.permute(1, 2, 0).reshape((C, B) + (2,) * n)
    axes = [2 + q for q in sigma]
    rest = [a for a in range(2, n + 2) if a not in axes]
    M = x.permute([0, 1] + axes + rest).reshape(C, B, 2 ** s, 2 ** (n - s))
    K = torch.zeros((B, B), dtype=torch.float64, device=psi.device)
    if s <= n - s:
        R = torch.einsum("cbar,cbsr->cbas", M, torch.conj(M)).reshape(C, B, -1)
        for c in range(C):
            K += torch.real(R[c] @ torch.conj(R[c]).T).double()
        return K
    for c in range(C):
        for i in range(B):
            T = torch.einsum("ab,jac->jbc", torch.conj(M[c, i]), M[c])
            K[i] += torch.sum(torch.abs(T) ** 2, dim=(1, 2)).double()
    return K


def presheaf_mean(tc: TCircuit, psi_tr, d: dict, angle_list: list) -> dict:
    """pipeline.presheaf_kernels averaged over the draws: angle_list = the draws' (L, k) arrays, already drawn by the
    caller's generator in the CPU order. Returns {kind: (B, B) float64 numpy}."""
    sig = {kind: s for kind, s in P.sigmas(d).items() if s}
    acc = {kind: None for kind in sig}
    D = len(angle_list)
    for s, e in _chunks(D, psi_tr.shape[1], tc.n, tc.itemsize):
        out = tc.run(tc.states(psi_tr, e - s), torch.as_tensor(np.array(angle_list[s:e]), device=tc.dev))
        for kind, sl in sig.items():
            Ksum = sum(_kernel_sum(out, d["n"], sg) for sg in sl) / len(sl)
            acc[kind] = Ksum if acc[kind] is None else acc[kind] + Ksum
    return {kind: (v / D).cpu().numpy() for kind, v in acc.items()}


# ================================================================ checks
def _random_case(n: int, B: int, seed: int):
    """Generators of every kind pipeline.Gate has: diagonal (ZZ sum), commuting (X sum and a commuting XX/YY pair),
    non-commuting (X + Z on overlapping qubits: dense up to 2^10, sparse above)."""
    rng = np.random.default_rng(seed)
    I = "I" * n

    def put(pos, ch):
        s = list(I)
        for p, c in zip(pos, ch):
            s[p] = c
        return "".join(s)
    gens = [("ZZ", {put((q, q + 1), "ZZ"): 1.0 for q in range(n - 1)}),
            ("X", {put((q,), "X"): 1.0 for q in range(n)}),
            ("XXYY", {put((0, 1), "XX"): 0.7, put((0, 1), "YY"): 0.3}),
            ("mix", {put((0,), "X"): 1.0, put((0, 1), "ZZ"): 0.5, put((1,), "Y"): 0.2})]
    psi = rng.normal(size=(2 ** n, B)) + 1j * rng.normal(size=(2 ** n, B))
    psi /= np.linalg.norm(psi, axis=0)
    y = rng.choice([-1.0, 1.0], size=B)
    return gens, psi, y, rng


def checks(log=print) -> list:
    import dataset_run as DR
    res = []

    def add(name, worst, tol):
        ok = bool(worst < tol)
        res.append({"check": name, "worst": float(worst), "pass": ok})
        log(f"{'PASS' if ok else 'FAIL'}  {name}: worst {worst:.2e} (tolerance {tol:.0e})")

    dev = device()
    log(f"device: {dev}")
    for n in (4, 6, 11):
        gens, psi, y, rng = _random_case(n, 5, n)
        circ = P.Circuit(gens, n)
        kinds = sorted({g.kind for g in circ.gates})
        tc = TCircuit(circ, dev, double=True)
        L, k = 2, circ.k
        ang = rng.uniform(0, 2 * math.pi, size=(3, L, k))
        w = rng.uniform(-1, 1, size=(3, k))
        st = tc.states(psi, 3)
        T_ang, T_w = torch.as_tensor(ang, device=dev), torch.as_tensor(w, device=dev)
        out = tc.run(st, T_ang).cpu().numpy()
        add(f"n={n} run = pipeline.Circuit.run (gate kinds {kinds})",
            max(np.abs(out[:, c, :] - circ.run(psi, ang[c])).max() for c in range(3)), 1e-10)
        loss, g, gw, f = tc.loss_and_grad(st, torch.as_tensor(y, device=dev), T_ang, T_w)
        worst = 0.0
        for c in range(3):
            l0, g0, gw0, f0 = circ.loss_and_grad(psi, y, ang[c], w[c])
            worst = max(worst, abs(loss[c].item() - l0), np.abs(g[c].cpu().numpy() - g0).max(),
                        np.abs(gw[c].cpu().numpy() - gw0).max(), np.abs(f[c].cpu().numpy() - f0).max())
        add(f"n={n} loss, gradients and outputs = pipeline.Circuit.loss_and_grad", worst, 1e-10)
        if n == 4:
            h, fd = 1e-6, 0.0
            for (l, a) in [(0, 0), (1, 2), (1, 3)]:
                ap, am = ang[:1].copy(), ang[:1].copy()
                ap[0, l, a] += h
                am[0, l, a] -= h
                lp = tc.loss_and_grad(tc.states(psi, 1), torch.as_tensor(y, device=dev), torch.as_tensor(ap, device=dev), T_w[:1])[0].item()
                lm = tc.loss_and_grad(tc.states(psi, 1), torch.as_tensor(y, device=dev), torch.as_tensor(am, device=dev), T_w[:1])[0].item()
                fd = max(fd, abs((lp - lm) / (2 * h) - g[0, l, a].item()))
            add("n=4 gradient = central finite difference", fd, 1e-6)

    # whole steps against dataset_run, same seeds, few Adam steps
    n = 4
    gens, psi, y, rng = _random_case(n, 6, 1)
    psi_te, y_te = psi[:, :3], y[:3]
    circ = P.Circuit(gens, n)
    tc = TCircuit(circ, dev, double=True)
    obs = P.observables(circ.k)
    steps = 25
    old = DR.STEPS
    DR.STEPS = steps
    try:
        worst = 0.0
        configs = [(wv, np.random.default_rng([oi, 1, rs, 0])) for oi, wv in enumerate(obs.values()) for rs in range(2)]
        gpu = train_batch(tc, psi, y, psi_te, y_te, 2, configs, steps)
        j = 0
        for oi, wv in enumerate(obs.values()):
            for rs in range(2):
                cpu = DR.train(circ, psi, y, psi_te, y_te, 2, wv, np.random.default_rng([oi, 1, rs, 0]))
                for key in ("final_loss", "test_loss", "train_acc", "test_acc"):
                    worst = max(worst, abs(cpu[key] - gpu[j][key]))
                worst = max(worst, np.abs(cpu["curve"] - gpu[j]["curve"]).max(), np.abs(cpu["angles"] - gpu[j]["angles"]).max(),
                            np.abs(cpu["w"] - gpu[j]["w"]).max())
                j += 1
        add(f"training ({len(configs)} runs batched, {steps} Adam steps) = dataset_run.train", worst, 1e-9)
        worst = 0.0
        for oi, wv in enumerate(obs.values()):
            vc = DR.variance(circ, psi, y, 2, wv, np.random.default_rng([oi, 1, 99]))
            vg = variance_batch(tc, psi, y, 2, wv, np.random.default_rng([oi, 1, 99]), DR.STARTS)
            worst = max(worst, abs(vc["var_grad_first"] - vg["var_grad_first"]), abs(vc["mean_var_f"] - vg["mean_var_f"]))
        add(f"variance runs ({DR.STARTS} starts batched) = dataset_run.variance", worst, 1e-10)
    finally:
        DR.STEPS = old

    # presheaf, both forms of the kernel (small and large blocks)
    for n in (4, 5):
        gens, psi, y, rng = _random_case(n, 6, 10 + n)
        circ = P.Circuit(gens, n)
        tc = TCircuit(circ, dev, double=True)
        d = {"n": n, "support": ["Z" * n, "ZZ" + "I" * (n - 2), "I" + "Z" * (n - 1)]}
        draws = [rng.uniform(0, 2 * math.pi, size=(2, circ.k)) for _ in range(4)]
        gp = presheaf_mean(tc, psi, d, draws)
        cp = None
        for a in draws:
            Kd = P.presheaf_kernels(circ.run(psi, a), d)
            cp = Kd if cp is None else {s: cp[s] + Kd[s] for s in cp}
        cp = {s: v / len(draws) for s, v in cp.items()}
        add(f"n={n} presheaf kernels (blocks {sorted(len(s) for s in P.sigmas(d)['block'])}) = pipeline",
            max(np.abs(gp[s] - cp[s]).max() for s in cp), 1e-10)

    # single precision: same quantities, looser tolerance (the condition of 23 Nov: checks stay exact in double)
    gens, psi, y, rng = _random_case(6, 5, 3)
    circ = P.Circuit(gens, 6)
    tc = TCircuit(circ, dev, double=False)
    ang = rng.uniform(0, 2 * math.pi, size=(1, 3, circ.k))
    w = rng.uniform(-1, 1, size=(1, circ.k))
    loss, g, _, _ = tc.loss_and_grad(tc.states(psi, 1), torch.as_tensor(y, device=dev), torch.as_tensor(ang, device=dev),
                                     torch.as_tensor(w, device=dev))
    l0, g0, _, _ = circ.loss_and_grad(psi, y, ang[0], w[0])
    add("single precision: loss and gradients against pipeline (n=6, 3 rounds)",
        max(abs(loss[0].item() - l0), np.abs(g[0].cpu().numpy() - g0).max()), 1e-5)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        t0 = time.time()
        r = checks()
        print(f"{sum(x['pass'] for x in r)}/{len(r)} checks passed in {time.time() - t0:.1f} s")
        sys.exit(0 if all(x["pass"] for x in r) else 1)
    print(__doc__)
