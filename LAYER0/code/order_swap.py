"""order_swap.py — experiment A with the order of each round swapped (X before ZZ), and the time encoding.

WHAT THIS FILE DOES (Charbel, 17 Nov 2026: order changes behaviour in general and must be encoded; time, direction and
algebra chosen 11:33-11:34; "just write the code" 11:53)
  1. run_circuit_order / loss_and_grad_order   the circuit with either order in every round: "ZZ-X" (experiment A as
     written: e^{-i theta sum ZZ} then e^{-i phi sum X}) or "X-ZZ" (swapped); exact gradients by the adjoint method
     (Jones & Gacon 2020), the gate order reversed for "X-ZZ";
  2. swapped_order (context)   expA_circuits.train and .variance are reused unchanged, with the module's run_circuit and
     loss_and_grad replaced by the chosen order for the duration of the call; same seeds as experiment A, so both
     orders start from identical angles and differ only in the order;
  3. connection_word   the time encoding: the ordered word of operations written on each connection (one pass of the
     circuit per training iteration);
  4. main              both orders on the requested periodic problems, all observables and depths: the four behaviours
     (gradient variance, final loss, the loss curve for convergence speed, test accuracy).
KNOWN-ANSWER CHECKS: "ZZ-X" reproduces expA_circuits.loss_and_grad exactly (loss, gradients, outputs); the "X-ZZ"
gradient equals central finite differences (1e-6); the two Connectomes are identical except for the words.
Run:  python3 order_swap.py checks
      python3 order_swap.py run N [N ...]          (periodic problems with these n, both windows)
Outputs in results/order_swap/: runs.csv, curves.npz, words.csv, known_answer_checks.csv, run.log.
"""
from __future__ import annotations

import contextlib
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

OUT = HERE.parent / "results" / "order_swap"
ORDERS = ("ZZ-X", "X-ZZ")


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


# ---------------------------------------------------------------- 1. circuit and gradient in either order
def run_circuit_order(psi, angles, sp, order):
    """WHAT: U psi; each round applies its two gates in the given order; angles[l] = (theta_l, phi_l)."""
    for th, ph in angles:
        if order == "ZZ-X":
            psi = sp.apply_x(psi * np.exp(-1j * th * sp.zz), ph)
        else:
            psi = sp.apply_x(psi, ph) * np.exp(-1j * th * sp.zz)
    return psi


def loss_and_grad_order(psi0, y, angles, ab, sp, order):
    """WHAT: as expA_circuits.loss_and_grad, for either order. HOW: dL/dalpha = 2 Im <lambda|H|phi> at each gate,
    walking the gates backwards (last gate of a round first)."""
    a, b = ab
    n = sp.n
    phi = run_circuit_order(psi0, angles, sp, order)
    fx, fzz = E.sp_outputs(phi, sp)
    f = a * fx + b * fzz
    N = len(y)
    r = 2.0 * (f - y) / N
    loss = float(np.mean((f - y) ** 2))
    lam = r[:, None] * (a * sp.xsum(phi) / n + b * sp.zz * phi / n)
    g_ab = np.array([np.sum(r * fx), np.sum(r * fzz)])
    g = np.zeros_like(angles, dtype=float)

    def undo_x(l):
        nonlocal phi, lam
        g[l, 1] = 2.0 * np.imag(np.sum(np.conj(lam) * sp.xsum(phi)))
        phi = sp.apply_x(phi, -angles[l][1]); lam = sp.apply_x(lam, -angles[l][1])

    def undo_zz(l):
        nonlocal phi, lam
        g[l, 0] = 2.0 * np.imag(np.sum(np.conj(lam) * sp.zz * phi))
        phi = phi * np.exp(1j * angles[l][0] * sp.zz); lam = lam * np.exp(1j * angles[l][0] * sp.zz)

    for l in range(len(angles) - 1, -1, -1):
        if order == "ZZ-X":
            undo_x(l); undo_zz(l)
        else:
            undo_zz(l); undo_x(l)
    return loss, g, g_ab, f


# ---------------------------------------------------------------- 2. reuse expA's training and variance
@contextlib.contextmanager
def swapped_order(order):
    """WHAT: inside the block, expA_circuits.train / .variance run the circuit in `order`."""
    old = E.run_circuit, E.loss_and_grad
    E.run_circuit = lambda psi, angles, sp: run_circuit_order(psi, angles, sp, order)
    E.loss_and_grad = lambda psi0, y, angles, ab, sp: loss_and_grad_order(psi0, y, angles, ab, sp, order)
    try:
        yield
    finally:
        E.run_circuit, E.loss_and_grad = old


# ---------------------------------------------------------------- 3. the time encoding
def connection_word(order: str, L: int, obs: str) -> dict:
    """WHAT: the ordered word of operations on each connection (PERLA schedule, loops unrolled per iteration)."""
    gate = "sumZZ sumX" if order == "ZZ-X" else "sumX sumZZ"
    return {"input_connection_word": f"(({gate})^{L})^{E.STEPS}",
            "loss_update_connection_word": f"(loss[{obs}] update[Adam 0.001])^{E.STEPS}"}


# ---------------------------------------------------------------- checks
def checks() -> list:
    res = []
    task = sorted(t for t in tfim_task_ids() if ":TFIM-periodic:n=6:" in t)[0]
    d = load_tfim(task)
    sp = E.SymSpace(6)
    p = sp.embed(d["states"][d["split"] == "TRAIN"])
    y = d["y"][d["split"] == "TRAIN"].astype(float)
    rng = np.random.default_rng(3)
    ang = rng.uniform(0, 2 * math.pi, size=(4, 2)); ab = rng.uniform(0, 2 * math.pi, size=2)
    A = E.loss_and_grad(p, y, ang, ab, sp)
    B = loss_and_grad_order(p, y, ang, ab, sp, "ZZ-X")
    worst = max(abs(A[0] - B[0]), float(np.max(np.abs(A[1] - B[1]))), float(np.max(np.abs(A[3] - B[3]))))
    res.append({"check": "ZZ-X reproduces expA_circuits.loss_and_grad", "worst": worst, "pass": worst <= 1e-12})
    _, g, _, _ = loss_and_grad_order(p, y, ang, ab, sp, "X-ZZ")
    fd, h = np.zeros_like(ang), 1e-6
    for l in range(4):
        for k in range(2):
            e = np.zeros_like(ang); e[l, k] = h
            fd[l, k] = (loss_and_grad_order(p, y, ang + e, ab, sp, "X-ZZ")[0]
                        - loss_and_grad_order(p, y, ang - e, ab, sp, "X-ZZ")[0]) / (2 * h)
    worst = float(np.max(np.abs(g - fd)))
    res.append({"check": "X-ZZ adjoint gradient = central finite differences", "worst": worst, "pass": worst <= 1e-6})
    w1, w2 = connection_word("ZZ-X", 3, "X"), connection_word("X-ZZ", 3, "X")
    ok = w1["input_connection_word"] != w2["input_connection_word"] and \
        w1["loss_update_connection_word"] == w2["loss_update_connection_word"]
    res.append({"check": "the two Connectomes differ only in the input connections' words", "worst": 0.0, "pass": ok})
    return res


# ---------------------------------------------------------------- 4. run
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"=== order_swap.py {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")
    if sys.argv[1] == "checks":
        res = checks()
        with open(OUT / "known_answer_checks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["check", "worst", "pass"]); w.writeheader(); w.writerows(res)
        for r in res:
            log(f"{'PASS' if r['pass'] else 'FAIL'}  {r['check']}  (worst {r['worst']:.1e})")
        return
    ns = {int(x) for x in sys.argv[2:]}
    tasks = sorted([t for t in tfim_task_ids() if describe(t)["boundary"] == "periodic" and describe(t)["n"] in ns],
                   key=lambda t: (describe(t)["n"], describe(t)["window"]))
    old = {(r["task_id"], r["observable"], r["depth"], r["order"]) for r in csv.DictReader(open(OUT / "runs.csv"))} \
        if (OUT / "runs.csv").exists() else set()
    curves = dict(np.load(OUT / "curves.npz")) if (OUT / "curves.npz").exists() else {}
    for t in tasks:
        info = describe(t); n = info["n"]; d = load_tfim(t); sp = E.SymSpace(n)
        tr, te = d["split"] == "TRAIN", d["split"] == "TEST"
        psi_tr, psi_te = sp.embed(d["states"][tr]), sp.embed(d["states"][te])
        y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
        for oi, obs in enumerate(E.OBS):
            for di, (label, L) in enumerate(E.depths(E.dla_dimension(n)).items()):
                seed = [n, ("far", "near").index(info["window"]), oi, di]
                for order in ORDERS:
                    if (t, obs, label, order) in old:
                        continue
                    t0 = time.time()
                    with swapped_order(order):
                        tr_res = E.train(psi_tr, y_tr, psi_te, y_te, L, obs, sp, np.random.default_rng(seed + [0]))
                        var_res = E.variance(psi_tr, y_tr, L, obs, sp, np.random.default_rng(seed + [1]))
                    key = f"{n}_{info['window']}_{obs}_{label}_{order}"
                    curves[key] = tr_res["curve"]
                    row = {"task_id": t, "n": n, "window": info["window"], "observable": obs, "depth": label, "L": L,
                           "order": order, "loss_start": float(tr_res["curve"][0]),
                           "loss_100": float(tr_res["curve"][100]), "loss_250": float(tr_res["curve"][250]),
                           "loss_end": float(tr_res["curve"][-1]), "train_acc": tr_res["train_acc"],
                           "test_acc": tr_res["test_acc"], **var_res, **connection_word(order, L, obs),
                           "seconds": round(time.time() - t0, 1)}
                    new = not (OUT / "runs.csv").exists()
                    with open(OUT / "runs.csv", "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
                    np.savez(OUT / "curves.npz", **curves)
                    log(f"{key}: loss {row['loss_start']:.4f} -> {row['loss_end']:.4f}, test acc {row['test_acc']:.2f}, "
                        f"Var dL/dtheta1 {var_res['var_grad_first']:.3e}")
    log("done")


if __name__ == "__main__":
    main()
