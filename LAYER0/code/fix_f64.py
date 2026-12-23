"""fix_f64.py — every stored training result of the 18 Dec rerun recomputed in double precision (21 Dec 2026).

WHY (LOG.md, 21 Dec). The floor check (READINGS_LOCKED.md, first check) failed on the 17 PhonemeSpectra n = 11 problems.
Cause, found on class k: the trained observable was trained on the card in single precision (complex64), and on these
problems the labels' information lies in directions of the Lie coordinates 1e-10 to 1e-12 the size of the largest (the
COVARIANCE rescale gives c = 0.005 there). The stored best loss, 0.8617, is below the exact minimum over every setting of
the circuit, 0.8652, which is impossible; at the same stored angles the double-precision losses are 0.866 to 0.868. Two
fixes, approved by Charbel on 21 Dec as a change after the lock:
  (1) every stored loss and the comparison learner's test predictions are recomputed here in double precision, on the
      CPU (pipeline.Circuit, complex128), from the angles the run stored; the angles themselves are kept;
  (2) law_bounds.bounds keeps singular values down to numpy's machine-precision cut (max(N, d) eps s_max, as
      numpy.linalg.matrix_rank and lstsq use; Golub & Van Loan, Matrix Computations, 4th ed., §5.4.1) instead of 1e-10 s_max.

WHAT, for every row that build_dataset.py reads (AUDIT), in one pass per problem:
  losses    VP restarts: the least-squares readout at each restart's stored final angles (readout_vp.readout, ridge 0),
            as readout_vp.train_vp defines final_loss; the fixed observable at depth "at": its stored angles and weights;
            the comparison learner: its stored angles, the readout solved again at its CV ridge, train and TEST loss and
            the TEST predictions (saved in fix_f64/arrays/<stem>.npz as cmp_f_te).
  verdict   verdict_inputs.one_vp with these double-precision losses and predictions (close_*, Diebold-Mariano tests);
            the kernel ridge and Lewis refits are unchanged.
  floor     where the basis of g finished: F_OLS, F_ball and the floor check, exactly as eda_phase1.one computes them,
            with the fixed law_bounds.bounds and the double-precision losses.
OUT  results/fix_f64/fix_<J>of<K>.jsonl (resumable: done tasks are skipped), results/fix_f64/arrays/.
Usage (from LAYER0/code):  python3 fix_f64.py run K J      part J of K (0 <= J < K); DALAS_F64_NOFLOOR=1 skips the floor
                           python3 fix_f64.py floor LIST K J  the floor alone for the tasks of LIST (22 Dec, PPTI)
                           python3 fix_f64.py one TASK ROOT   one problem, ROOT the folder holding rows/ and arrays/
                           python3 fix_f64.py checks
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"
OUT = RES / "fix_f64"


def safe(t: str) -> str:
    return t.replace(":", "_").replace(" ", "_").replace("/", "_")


def floor_part(P, LB, fast_lie, d, r, st, y, gens, n, circ, vp_final, fixed_final) -> dict:
    """eda_phase1.one, steps 'g once' and 'floor law', with double-precision losses."""
    basis = fast_lie.lie_basis(gens, n, max_dim=r["dim_g"])["basis"]
    if len(basis) != r["dim_g"]:
        pl = P.lie_basis(gens)
        basis = pl["basis"] if pl["finished"] and len(pl["basis"]) == r["dim_g"] else basis
    if len(basis) != r["dim_g"]:
        raise RuntimeError(f"fast Lie basis dim {len(basis)} != stored dim_g {r['dim_g']}")
    C, names, pos = LB.lie_coords(basis)
    V = LB.v_vectors(st, n, C, names)
    floors = {}
    for name, wv in P.observables(circ.k).items():
        if name not in ("trained", "fixed"):
            continue
        rad = None if wv is None else float(np.linalg.norm(LB.obs_coords(P.observable_pauli(gens, wv), n, C, pos)))
        floors[name] = LB.bounds(V, y, rad)
    ok, nchk = True, 0
    for v in vp_final:
        ok &= v >= floors["trained"] - 1e-9
        nchk += 1
    if fixed_final:
        ok &= min(fixed_final) >= floors["fixed"] - 1e-9
        nchk += 1
    ybar2 = float(np.mean(y ** 2))
    return {"F_OLS_f64": floors["trained"] / ybar2, "F_ball_f64": floors["fixed"] / ybar2, "floor_ok_f64": bool(ok),
            "floor_checks_f64": nchk, "floor_margin_f64": float(min(vp_final) - floors["trained"]) if vp_final else None}


def one(task: str, root: Path) -> dict:
    import pipeline as P
    import readout_vp as RV
    import law_bounds as LB
    import fast_lie
    import verdict_inputs as VI
    fn = safe(task)
    r = json.loads((root / "rows" / f"{fn}.json").read_text())
    z = np.load(root / "arrays" / f"{fn}.npz", allow_pickle=True)
    d = P.load_problem(task)
    n = d["n"]
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
    st_tr, st_te = P.encode(d, tr), P.encode(d, te)
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    with outputs_of(circ) as (outs, dev):
        o = _one_body(task, root, r, z, d, n, tr, te, y_tr, y_te, st_tr, st_te, gens, circ, outs, RV, VI, P, LB, fast_lie, fn)
    o["device_f64"] = dev
    return o


@contextlib.contextmanager
def outputs_of(circ):
    """22 Dec: the circuit's outputs <G_a>/m_a, on the card in double precision (gpu_circuit.TCircuit, complex128) when
    DALAS_GPU=1 and the circuit has a GPU form, else pipeline.Circuit on the CPU (complex128). Both are double precision."""
    if os.environ.get("DALAS_GPU") == "1":
        import dataset_run as DR
        import gpu_circuit as G
        with DR.gpu_session(circ, double=True) as tc:
            if tc is not None:
                def outs(psi, ang):
                    a = G.torch.as_tensor(np.asarray(ang, float)[None], device=tc.dev)
                    return tc.outputs(tc.run(tc.states(psi, 1), a))[0].cpu().numpy().astype(float)
                yield outs, "cuda, complex128"
                return
    yield (lambda psi, ang: circ.outputs(circ.run(psi, np.asarray(ang, float)))), "cpu, complex128"


def _one_body(task, root, r, z, d, n, tr, te, y_tr, y_te, st_tr, st_te, gens, circ, outs, RV, VI, P, LB, fast_lie, fn):
    bv = r["behaviour_vp"]
    runs = bv["trained|at"]["runs"]
    o = {"task": task, "root": str(root), "type": r["type"], "n": n, "device": r.get("behaviour_device")}
    vp = []
    for i in range(len(runs)):
        O = outs(st_tr, z[f"vp_angles_{i}"])
        w = RV.readout(O, y_tr)
        vp.append(float(np.mean((w @ O - y_tr) ** 2)))
    o["vp_final_f64"] = vp
    o["vp_final_stored"] = [float(x["final_loss"]) for x in runs]
    o["best_loss_f64"] = min(vp)
    o["trainability_gap_f64"] = float(np.mean(np.array(vp) - min(vp)))
    fixed = []
    i = 0
    while f"angles_fixed_at_{i}" in z.files:
        O = outs(st_tr, z[f"angles_fixed_at_{i}"])
        fixed.append(float(np.mean((np.asarray(z[f"w_fixed_at_{i}"], float) @ O - y_tr) ** 2)))
        i += 1
    o["fixed_at_final_f64"] = fixed
    o["fixed_at_best_stored"] = (r["behaviour"].get("fixed|at") or {}).get("best_final_loss")
    ang = np.asarray(z["vp_cmp_angles"], float)
    ridge = float(bv["cv"]["ridge"])
    Otr = outs(st_tr, ang)
    w = RV.readout(Otr, y_tr, ridge)
    f_te = w @ outs(st_te, ang)
    o["cmp_train_f64"] = float(np.mean((w @ Otr - y_tr) ** 2))
    o["cmp_test_f64"] = float(np.mean((f_te - y_te) ** 2))
    o["cmp_test_stored"] = float(bv["comparison"]["test_loss"])
    o["cmp_f32_minus_f64_max"] = float(np.max(np.abs(np.asarray(z["vp_cmp_f_te"], float) - f_te)))
    o["contrast_f64"] = float(r["classical_krr"]["test_mse"] - o["cmp_test_f64"])
    (OUT / "arrays").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "arrays" / f"{fn}.npz", cmp_f_te=f_te, cmp_w=w, vp_final=np.array(vp))
    VI.ROOT = root
    v = VI.one_vp(task, override={"fin": np.array(vp), "f_te": f_te})
    o["verdict_f64"] = v
    if r.get("dim_g_finished") and not os.environ.get("DALAS_F64_NOFLOOR"):   # 22 Dec: the floor can run apart (floor)
        o.update(floor_part(P, LB, fast_lie, d, r, st_tr, y_tr, gens, n, circ, vp, fixed))
    return o


def one_floor(task: str, root: Path) -> dict:
    """22 Dec: the floor part alone (F_OLS, F_ball, floor check with the double-precision losses), for the PPTI: the
    dense Lie basis is the costly step (62 core-hours over the 463 problems in the readings pass of Dec)."""
    import pipeline as P
    import readout_vp as RV
    import law_bounds as LB
    import fast_lie
    fn = safe(task)
    r = json.loads((root / "rows" / f"{fn}.json").read_text())
    z = np.load(root / "arrays" / f"{fn}.npz", allow_pickle=True)
    d = P.load_problem(task)
    n = d["n"]
    tr = np.flatnonzero(d["split"] == "TRAIN")
    y_tr = d["y"][tr].astype(float)
    st_tr = P.encode(d, tr)
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    vp = []
    for i in range(len(r["behaviour_vp"]["trained|at"]["runs"])):
        O = circ.outputs(circ.run(st_tr, np.asarray(z[f"vp_angles_{i}"], float)))
        vp.append(float(np.mean((RV.readout(O, y_tr) @ O - y_tr) ** 2)))
    fixed = []
    i = 0
    while f"angles_fixed_at_{i}" in z.files:
        O = circ.outputs(circ.run(st_tr, np.asarray(z[f"angles_fixed_at_{i}"], float)))
        fixed.append(float(np.mean((np.asarray(z[f"w_fixed_at_{i}"], float) @ O - y_tr) ** 2)))
        i += 1
    o = {"task": task, "root": str(root), "type": r["type"], "n": n, "dim_g": r["dim_g"], "vp_final_f64": vp}
    o.update(floor_part(P, LB, fast_lie, d, r, st_tr, y_tr, gens, n, circ, vp, fixed))
    return o


def run_list(listfile: str, K: int, J: int) -> None:
    """22 Dec: one() (no floor: set DALAS_F64_NOFLOOR=1) for the tasks of listfile ('task<TAB>root relative to LAYER0'),
    into results/fix_f64/fix_<J>of<K>.jsonl; resumable."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"fix_{J}of{K}.jsonl"
    seen = set()
    if path.exists():
        seen = {json.loads(l)["task"] for l in path.open() if l.strip() and "error" not in json.loads(l)}
    items = [l.rstrip("\n").split("\t") for l in open(listfile) if l.strip()]
    for i, (t, rel) in enumerate(items):
        if i % K != J or t in seen:
            continue
        t0 = time.time()
        try:
            o = one(t, HERE.parent / rel)
        except Exception as e:  # noqa: BLE001
            o = {"task": t, "root": rel, "error": repr(e)[:300], "trace": traceback.format_exc(limit=4)[-800:]}
        o["seconds"] = round(time.time() - t0, 1)
        with path.open("a") as f:
            f.write(json.dumps(o, default=float) + "\n")
        print(t, "ok" if "error" not in o else "ERROR", o["seconds"], flush=True)


def gpucheck(task: str, root: Path) -> bool:
    """22 Dec, known answer fixed before running: the card's double-precision outputs equal pipeline.Circuit's on the
    CPU to 1e-10 (absolute, outputs of size <= 1), at every stored VP angle set of one problem."""
    import pipeline as P
    fn = safe(task)
    z = np.load(root / "arrays" / f"{fn}.npz", allow_pickle=True)
    d = P.load_problem(task)
    tr = np.flatnonzero(d["split"] == "TRAIN")
    st = P.encode(d, tr)
    circ = P.Circuit(P.generators(d), d["n"])
    os.environ["DALAS_GPU"] = "1"
    worst = 0.0
    with outputs_of(circ) as (outs, dev):
        if not dev.startswith("cuda"):
            print("gpucheck: no GPU form for this circuit, nothing compared: FAIL")
            return False
        i = 0
        while f"vp_angles_{i}" in z.files:
            a = z[f"vp_angles_{i}"]
            b = np.asarray(a, float) + (1e-3 if os.environ.get("DALAS_GPUCHECK_BREAK") else 0.0)   # must then FAIL
            worst = max(worst, float(np.max(np.abs(outs(st, a) - circ.outputs(circ.run(st, b))))))
            i += 1
    ok = worst < 1e-10
    print(f"gpucheck {task}: worst |card - cpu| = {worst:.2e}", "PASS" if ok else "FAIL")
    return ok


def run_floor(listfile: str, K: int, J: int) -> None:
    """listfile: lines 'task<TAB>root relative to LAYER0'; writes results/fix_f64/floor_<J>of<K>.jsonl."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"floor_{J}of{K}.jsonl"
    seen = set()
    if path.exists():
        seen = {json.loads(l)["task"] for l in path.open() if l.strip() and "error" not in json.loads(l)}
    items = [l.rstrip("\n").split("\t") for l in open(listfile) if l.strip()]
    for i, (t, rel) in enumerate(items):
        if i % K != J or t in seen:
            continue
        t0 = time.time()
        try:
            o = one_floor(t, HERE.parent / rel)
        except Exception as e:  # noqa: BLE001
            o = {"task": t, "root": rel, "error": repr(e)[:300], "trace": traceback.format_exc(limit=4)[-800:]}
        o["seconds"] = round(time.time() - t0, 1)
        with path.open("a") as f:
            f.write(json.dumps(o, default=float) + "\n")
        print(t, "ok" if "error" not in o else "ERROR", o["seconds"], flush=True)


def tasks() -> list:
    import build_dataset as BD
    rows = BD.target_rows()
    out = []
    for t, e in sorted(rows.items()):
        g = e.get("tgt")
        if g is not None and (g.get("status") or {}).get("behaviour_vp") == "ok":
            out.append((t, Path(e["root"])))
    return out


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"fix_{J}of{K}.jsonl"
    seen = set()
    if path.exists():
        seen = {json.loads(l)["task"] for l in path.open() if l.strip() and "error" not in json.loads(l)}
    for i, (t, root) in enumerate(tasks()):
        if i % K != J or t in seen:
            continue
        t0 = time.time()
        try:
            o = one(t, root)
        except Exception as e:  # noqa: BLE001
            o = {"task": t, "root": str(root), "error": repr(e)[:300], "trace": traceback.format_exc(limit=4)[-800:]}
        o["seconds"] = round(time.time() - t0, 1)
        with path.open("a") as f:
            f.write(json.dumps(o, default=float) + "\n")
        print(t, "ok" if "error" not in o else "ERROR", o["seconds"], flush=True)


def checks() -> bool:
    """known answers for the cut of law_bounds.bounds and the readout."""
    import law_bounds as LB
    import readout_vp as RV
    ok = True
    rng = np.random.default_rng(0)
    # a design whose second direction is 1e-11 the size of the first: the label lies along it, so the exact floor is 0
    N = 50
    a = rng.normal(size=N)
    b = rng.normal(size=N)
    b -= a * (a @ b) / (a @ a)
    V = np.column_stack([a, 1e-11 * b])
    y = b / np.linalg.norm(b) * math.sqrt(N)
    fl = LB.bounds(V, y, None)
    good = fl < 1e-6
    print("bounds keeps a direction 1e-11 the size of the largest (exact floor 0):", f"{fl:.2e}", "PASS" if good else "FAIL")
    ok &= good
    # and drops an exactly dependent column (rank 1 design, three equal columns): floor = residual of one column
    W = np.column_stack([a, a, a])
    ref = float(np.mean((y - a * (a @ y) / (a @ a)) ** 2))
    good = abs(LB.bounds(W, y, None) - ref) < 1e-10
    print("bounds on three equal columns equals the one-column fit:", "PASS" if good else "FAIL")
    ok &= good
    # readout = numpy least squares; its loss never below the floor of the same design
    O = rng.normal(size=(4, N))
    w = RV.readout(O, y)
    good = np.mean((w @ O - y) ** 2) >= LB.bounds(O.T, y, None) - 1e-12
    print("readout loss >= bounds on the same outputs:", "PASS" if good else "FAIL")
    ok &= good
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "checks"
    if cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "runlist":
        run_list(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "gpucheck":
        sys.exit(0 if gpucheck(sys.argv[2], Path(sys.argv[3])) else 1)
    elif cmd == "floor":
        run_floor(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "one":
        OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else OUT
        print(json.dumps(one(sys.argv[2], Path(sys.argv[3])), indent=1, default=float))
    else:
        sys.exit(0 if checks() else 1)
