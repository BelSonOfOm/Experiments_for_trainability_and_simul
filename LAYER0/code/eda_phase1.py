"""EDA and structure checks on the phase-1 rows (23 Nov 2026). No predictor; nothing is correlated with a training outcome.
The only outcome touched is the pass/fail of the floor law (best loss >= floor), a bug check.

WHAT, per problem (one JSON line in results/eda_phase1/checks.jsonl):
  description : type, n, family, N, dim g, r*, Betti numbers of layer 0 at r*, layer-0 sizes, Krylov, QFIM rank,
                commutant (and the check sum D.d = 2^n), free-fermion test, toric quadratic total, gluing alignment.
  1. structure accuracy : |v_i|^2 = stored g-purity; f_theta(x) = <v(x), w(theta)> and |w| = |O|_HS (LAWS.md §1);
                test 1 (rank correlation of the layer-0 FGW distance with the coupling cos(v_i, v_j); mean coupling of
                pairs connected at r* minus unconnected); factorisation residual rho_fact (READINGS_LOCKED.md).
  2. the readings : F_OLS, F_ball, coherence R, log g (Huang et al., K_g), label roughness on layer 0, zc_gap.
  3. the laws : floor law (every stored best loss >= L_ball or L_OLS, LAWS.md §2); Ragone et al. Thm 1 for one input,
                ratio of the measured mean Var f_i (500 random starts, depth "above", observable G0) to
                mean(P_g(rho_i)) P_g(O) / dim g (exact only when g is simple and the circuit is a 2-design on it).
Rows are read from results/hetzner_s1, results/hetzner_s2 and results/dataset (first found).

Usage:  python3 eda_phase1.py checks             known answers of the helpers
        python3 eda_phase1.py run K J            process shard J of K (resumable; skips tasks already written)
        python3 eda_phase1.py summary            counts of passes and failures
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.stats import spearmanr
from scipy.linalg import sqrtm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import law_bounds as LB          # noqa: E402
import pipeline as P             # noqa: E402
import dataset_run as DR         # noqa: E402
import fast_lie                  # noqa: E402
from layer1_build import zhou_laplacian   # noqa: E402

RES = HERE.parent / "results"
SOURCES = [RES / "hetzner_s1" / "dataset", RES / "hetzner_s2" / "dataset", RES / "dataset"]
OUT = RES / "eda_phase1"
if os.environ.get("DALAS_EDA_PHASE1"):          # 25 Nov: the merged phase 1 (merge_phase1.py), output kept apart
    SOURCES = [RES / "phase1"]
    OUT = RES / "eda_phase1_full"
if os.environ.get("DALAS_READINGS_ROOT"):      # 12 Dec: phase II on a PPTI machine (rows, arrays, layer0 under ROOT)
    SOURCES = [Path(os.environ["DALAS_READINGS_ROOT"])]
    OUT = Path(os.environ["DALAS_READINGS_ROOT"]) / "readings" / "eda"


def toric_readings(ts: dict, pairs: float) -> tuple:
    """delta_2 and kappa_2 of READINGS_LOCKED.md (21 Nov) from a COMPLETE scan: delta_2 = 1 - distinct footprints of two
    connections / bags of two (m(m+1)/2), kappa_2 = (-sum beta_1 + sum beta_2 - sum beta_3) / distinct footprints."""
    m = ts["total_multidegrees"]
    d2 = 1.0 - m / pairs
    k2 = (-ts["total_sum_beta1"] + ts["total_sum_beta2"] - ts["total_sum_beta3"]) / m
    return d2, k2


def fname(t: str) -> str:
    return t.replace(":", "_").replace(" ", "_").replace("/", "_")   # as dataset_run.fname (26 Nov: "/" was missing)


def find(sub: str, name: str):
    for s in SOURCES:
        p = s / sub / name
        if p.exists():
            return p
    return None


def done_tasks() -> list:
    seen = {}
    for s in SOURCES:
        for f in sorted((s / "rows").glob("*.json")):
            if f.name in seen:
                continue
            r = json.loads(f.read_text())
            if r.get("done"):
                seen[f.name] = r["task_id"]
    return sorted(seen.values())


def F(x):
    return None if x is None else float(x)


def rank1_fit(E: np.ndarray, G: np.ndarray) -> float:
    """WHAT: relative residual of min_s sum_{(i,j) in E} (s_i s_j - G_ij)^2. HOW: scipy least_squares, sparse Jacobian,
    start sqrt(diag G). Checked: 0 on an exact rank-1 Gram, in (0, 1) on a random one."""
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix
    N = G.shape[0]
    i, j = E[:, 0], E[:, 1]
    t = G[i, j]
    m = len(t)
    rr = np.arange(m)

    def jac(s):
        return coo_matrix((np.r_[s[j], s[i]], (np.r_[rr, rr], np.r_[i, j])), shape=(m, N))
    s0 = np.sqrt(np.maximum(np.diag(G), 1e-30))
    s = least_squares(lambda s: s[i] * s[j] - t, s0, jac=jac, method="trf", x_scale="jac").x
    return float(np.linalg.norm(s[i] * s[j] - t) / max(np.linalg.norm(t), 1e-300))


def layer0(task: str):
    z = np.load(find("layer0", f"{fname(task)}.npz"))
    D = z["D"]
    conns = [[int(x) for x in c if x >= 0] for c in z["conns"]]
    E = sorted({(min(a, b), max(a, b)) for c in conns for k, a in enumerate(c) for b in c[k + 1:]})
    return D, D.shape[0], conns, (np.array(E) if E else np.zeros((0, 2), int))


def zhou_lowmem(N: int, edges: list) -> np.ndarray:
    """WHAT: the same matrix as layer1_build.zhou_laplacian with unit weights, I - Dv^-1/2 (sum_e 1_e 1_e^T / |e|) Dv^-1/2,
    Dv = number of hyperedges at v, accumulated edge by edge (grouped by size) instead of through the dense N x |E|
    incidence matrix, which needs 2 x 1.9 GB on 210 inputs with 1.1 million triangles (23 Nov 2026)."""
    A = np.zeros((N, N)); dv = np.zeros(N)
    by = {}
    for e in edges:
        by.setdefault(len(e), []).append(e)
    for k, es in by.items():
        M = np.array(es, dtype=np.int64)
        np.add.at(dv, M.ravel(), 1.0)
        for a in range(k):
            for b in range(k):
                np.add.at(A, (M[:, a], M[:, b]), 1.0 / k)
    s = 1.0 / np.sqrt(dv)
    return np.eye(N) - s[:, None] * A * s[None, :]


def roughness(conns: list, N: int, y: np.ndarray):
    """WHAT: label roughness y~^T Delta y~ / y~^T y~ on layer 0 (Zhou Laplacian, unit weights), inputs with >= 1 connection."""
    deg = np.zeros(N)
    for c in conns:
        for v in c:
            deg[v] += 1
    keep = np.flatnonzero(deg > 0)
    if len(keep) < 2:
        return None
    idx = {v: k for k, v in enumerate(keep)}
    cc = [[idx[v] for v in c] for c in conns if len(c) >= 2]
    Lap = zhou_lowmem(len(keep), cc)
    yt = y[keep] - y[keep].mean()
    return F(yt @ Lap @ yt / (yt @ yt)) if yt @ yt > 0 else None


def one(task: str) -> dict:
    r = json.loads(find("rows", f"{fname(task)}.json").read_text())
    com = r.get("commutant") or {}
    o = dict(task=task, type=r["type"], n=r["n"], group=r["group"], N=r["N_train"], dim_g=r["dim_g"],
             dim_g_finished=r["dim_g_finished"], r_star=r["r_star"], b0=r["b0_at_r_star"], b1=r["b1_at_r_star"],
             edges=r["layer0_edges"], triangles=r["layer0_triangles"], purity_mean=r.get("purity_states_mean"),
             krylov=r["krylov_dim"], qfim=r["qfim_rank"], commutant_dim=com.get("dim_C"),
             sumDd_ok=(com.get("sum_Dd") == 2 ** r["n"]) if com else None,
             free_fermion=r["free_fermion_generators"], quad_total=(r.get("toric_summary") or {}).get("quadratic_total"))
    gl = r.get("gluing") or {}
    if gl:
        o["glue_align_median"] = F(np.median([v["alignment"] for v in gl.values()]))
        o["glue_mantel_sig_frac"] = F(np.mean([v["mantel_p"] <= 0.01 for v in gl.values()]))
    arr = find("arrays", f"{fname(task)}.npz")
    if arr is not None:
        z = np.load(arr, allow_pickle=True)
        keys = [k for k in z.files if k.startswith("zhou_C_") and k.endswith("_at")]   # the stored C weighting (mixX); 23 Nov fix
        key = keys[0] if len(keys) == 1 else None
        if key is not None:
            ev = np.sort(z[key])
            nz = ev[ev > 1e-9]
            o["zc_gap"] = F(nz[0]) if len(nz) else None
    d = P.load_problem(task)
    n = d["n"]
    tr = np.flatnonzero(d["split"] == "TRAIN")
    y = d["y"][tr].astype(float)
    D, N, conns, E = layer0(task)
    o["roughness"] = roughness(conns, N, y)
    ts = r.get("toric_summary") or {}
    o["toric_complete"] = r.get("toric") == "complete"
    if o["toric_complete"] and ts.get("total_multidegrees"):
        o["delta2"], o["kappa2"] = map(F, toric_readings(ts, r["toric_pairs"]))
    if not r["dim_g_finished"]:
        return o
    # ---- g once
    st = P.encode(d, tr)
    gens = P.generators(d)
    basis = fast_lie.lie_basis(gens, n, max_dim=r["dim_g"])["basis"]   # same span as P.lie_basis, dense matrices (fast_lie.py check)
    if len(basis) != r["dim_g"]:
        # 13 Dec: on TFIM and DISORDERED chains at n = 9-11 the dense floating closure keeps rounding noise and passes the
        # stored dim g (the overshoot found on 7 Dec); the stored value is the exact one (dim_g.py), so the closure of
        # pipeline.lie_basis, which produced it, is used instead, and still required to match it
        pl = P.lie_basis(gens)
        basis = pl["basis"] if pl["finished"] and len(pl["basis"]) == r["dim_g"] else basis
    if len(basis) != r["dim_g"]:
        raise RuntimeError(f"fast Lie basis dim {len(basis) or '> stored'} != stored dim_g {r['dim_g']}")
    C, names, pos = LB.lie_coords(basis)
    V = LB.v_vectors(st, n, C, names)
    nv2 = (V ** 2).sum(1)
    # 1. identities (as law_bounds.one, one basis)
    pur = P.purities(basis, n, st, [])["states"]
    id1 = float(np.max(np.abs(nv2 - pur)))
    circ = P.Circuit(gens, n)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        ang, wv = rng.uniform(0, 2 * math.pi, (3, circ.k)), rng.normal(size=circ.k)
        f = wv @ circ.outputs(circ.run(st, ang))
        Om = LB.full_matrix(P.observable_pauli(gens, wv), n)
        Uc = circ.run(np.eye(2 ** n, dtype=complex), ang)
        W = Uc.conj().T @ Om @ Uc
        w = C @ np.array([np.trace(W @ LB.full_matrix({s: 1.0}, n)).real for s in names]) / math.sqrt(2 ** n)
        worst = max(worst, np.max(np.abs(f - V @ w)), abs(np.linalg.norm(w) - np.linalg.norm(Om)))
    o.update(purity_identity_worst=id1, linear_model_worst=F(worst), identity_ok=bool(id1 < 1e-12 and worst < 1e-10))
    # 3. floor law (pass/fail only)
    floors, ok = {}, True
    nchk = 0
    for name, wv in P.observables(circ.k).items():
        rad = None if wv is None else float(np.linalg.norm(LB.obs_coords(P.observable_pauli(gens, wv), n, C, pos)))
        floors[name] = LB.bounds(V, y, rad)
        for lab in ("below", "at", "above"):
            key = f"{name}|{lab}"
            if key in r["behaviour"]:                    # 18 Dec (audit): the rerun trains only some of them
                ok &= r["behaviour"][key]["best_final_loss"] >= floors[name] - 1e-9
                nchk += 1
    for run_ in ((r.get("behaviour_vp") or {}).get("trained|at") or {}).get("runs", []):   # 18 Dec: every VP restart
        ok &= run_["final_loss"] >= floors["trained"] - 1e-9
        nchk += 1
    o.update(floor_ok=bool(ok), floor_checks=nchk)
    # 2. readings
    ybar2 = float(np.mean(y ** 2))
    o["F_OLS"] = F(floors["trained"] / ybar2)
    o["F_ball"] = F(floors["fixed"] / ybar2)
    vbar = V.mean(0)
    o["coherence_R"] = F(vbar @ vbar / np.mean(nv2))
    G = V @ V.T
    nv = np.sqrt(nv2)
    cos = G / np.maximum(np.outer(nv, nv), 1e-300)
    iu = np.triu_indices(N, 1)
    mask = np.zeros((N, N), bool)
    if len(E):
        mask[E[:, 0], E[:, 1]] = True
    conn, unc = cos[iu][mask[iu]], cos[iu][~mask[iu]]
    o["test1_spearman"] = F(spearmanr(D[iu], cos[iu]).correlation)
    o["test1_conn_minus_unconn"] = F(conn.mean() - unc.mean()) if len(conn) and len(unc) else None
    o["rho_fact"] = rank1_fit(E, G) if len(E) else None
    if o.get("delta2") is not None and o["rho_fact"] is not None:
        o["delta2_x_1m_rho"] = F(o["delta2"] * (1 - o["rho_fact"]))
    # 3. Ragone, one input
    meas = (r["behaviour"].get("G0|above") or {}).get("mean_var_f")     # 18 Dec: absent from the audit's rerun
    pred = float(np.mean(nv2)) * r["purity_observables"][0] / r["dim_g"]
    o["ragone_ratio"] = F(meas / pred) if meas and pred > 0 else None
    # Huang geometric difference with K_g
    try:
        X, _ = DR.coefficient_matrix([d["paulis"][i] for i in tr])
        prm = r["classical_krr"]["params"]
        KC = np.exp(-prm["gamma"] * ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        rK = np.real(sqrtm(G * (N / np.trace(G))))
        M = rK @ np.linalg.solve(KC + prm["alpha"] * np.eye(N), rK)
        o["log_g"] = F(0.5 * math.log(max(np.linalg.norm(M, 2), 1e-300)))
    except Exception as e:  # noqa: BLE001
        o["log_g_error"] = repr(e)[:200]
    return o


def checks() -> bool:
    rng = np.random.default_rng(0)
    N = 40
    s = rng.uniform(0.5, 2, N)
    E = np.array([(a, b) for a in range(N) for b in range(a + 1, N) if rng.random() < 0.3])
    X = rng.normal(size=(N, 10))
    a, b = rank1_fit(E, np.outer(s, s)), rank1_fit(E, X @ X.T)
    ok = a < 1e-8 and 0 < b < 1
    worst = 0.0
    for trial in range(20):                       # zhou_lowmem against layer1_build.zhou_laplacian
        n0 = int(rng.integers(5, 30))
        es = [sorted(rng.choice(n0, size=int(rng.integers(2, 4)), replace=False).tolist()) for _ in range(int(rng.integers(5, 80)))]
        used = sorted({v for e in es for v in e}); ix = {v: k for k, v in enumerate(used)}
        es = [[ix[v] for v in e] for e in es]
        L1 = zhou_laplacian(len(used), [{"vertices": e} for e in es], np.ones(len(es)))
        worst = max(worst, float(np.abs(L1 - zhou_lowmem(len(used), es)).max()))
    ok &= worst < 1e-12
    import toric_complete as TC                   # 25 Nov: delta_2, kappa_2 on the 4-cycle (one quadric t01 t23 = t12 t30)
    c4 = [(0, 1), (1, 2), (2, 3), (0, 3)]
    res = TC.run(c4, 4)
    d2, k2 = toric_readings(TC.summary(res["agg"], res["Q"]), len(c4) * (len(c4) + 1) / 2)
    good = abs(d2 - 0.1) < 1e-12 and abs(k2 + 1 / 9) < 1e-12
    ok &= good
    print(f"toric readings on the 4-cycle: delta_2 {d2:.6f} (want 0.1), kappa_2 {k2:.6f} (want -1/9)", "ok" if good else "FAIL")
    print(f"zhou_lowmem vs zhou_laplacian, 20 random hypergraphs: max difference {worst:.1e}", "ok" if worst < 1e-12 else "FAIL")
    print(f"rank-1 fit: exact {a:.2e} (want 0), random {b:.3f} (want in (0,1))", "ok" if ok else "FAIL")
    return ok


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"checks_{J}of{K}.jsonl"
    have = set()                                 # 26 Nov: a task counts as done only with a line without "error";
    for f in OUT.glob("checks_*.jsonl"):         # the tasks left are split evenly over the K shards
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                if "error" not in o:
                    have.add(o["task"])
    for t in [t for i, t in enumerate(done_tasks()) if i % K == J and t not in have]:   # 13 Dec: stable split (roughness_null.py)
        t0 = time.time()
        try:
            o = one(t)
        except Exception as e:  # noqa: BLE001
            o = dict(task=t, error=repr(e)[:300])
        o["sec"] = round(time.time() - t0, 1)
        with out.open("a") as f:
            f.write(json.dumps(o, default=float) + "\n")
        print(f"{o['sec']:7.1f}s  {t}", flush=True)


def summary() -> None:
    L = [json.loads(l) for f in OUT.glob("checks_*.jsonl") for l in f.open() if l.strip()]
    print(len(L), "of", len(done_tasks()), "problems;", sum("error" in o for o in L), "errors")
    for k in ("identity_ok", "floor_ok", "sumDd_ok"):
        v = [o[k] for o in L if o.get(k) is not None]
        print(f"{k}: {sum(v)} / {len(v)} pass")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "checks":
        sys.exit(0 if checks() else 1)
    if cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summary()
