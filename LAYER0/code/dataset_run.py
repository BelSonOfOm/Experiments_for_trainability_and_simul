"""dataset_run.py — the full run of the circuit dataset: every feature and label ingredient, one problem at a time.

WHAT THIS FILE DOES (decisions of 19 Nov 2026, 12:11-12:41, Charbel having handed the technical calls to Claude;
see LAYER0/LOG.md). For one problem of data_final, with the pieces of pipeline.py:
  layer 0      FGW (q = 1, alpha = 1/2) between training inputs (wiring: no-path pairs at 10 x the largest distance),
               intrinsic Čech filtration, r* by option A, layer 0 at r* (edges, triangles, components); saved in
               layer0/<task>.npz for toric_complete.py. Problems with more than CECH_MAX training inputs (the eight
               large COVARIANCE problems) get their layer 0 from persistence_large.py; the one whose triangle values
               exceed JOB_MEM_GB (3 447 inputs, about 55 GB) waits for a large-memory node, its layer-0 steps "deferred"
               until a run with DALAS_LARGE_NODE=1 redoes them.
  circuit      generators (HVA rule, lift D2), dim g (lie_basis), Krylov dimension, QFIM saturation, depths
               below / at / above (Larocca et al. 2023, Defs. 3-4).
  behaviour    for each observable kind (each generator, their equal combination, the trained combination) and depth:
               RESTARTS training runs (Adam, rate 0.001, 500 steps, as experiment A): final training loss, test loss
               and accuracy, convergence (iterations to 90 % of the decrease, linear rate; 17 Nov), trained angles;
               over STARTS random starts: Var dL/d(first angle) (McClean et al. 2018) and the mean over inputs of Var f
               (Ragone et al. 2024).
  structure    g-purities (Ragone et al. 2024), C = ||[G, M(x)]|| for every training input, commutant (Moudgalya &
               Motrunich 2023), layer 1 and the Connectome's Zhou spectra for every reading (9 Nov), presheaf kernels
               at random angles (mean over PRESHEAF_DRAWS draws) and at trained angles, and the gluing test (centred
               kernel alignment and Mantel test against I - Delta; 17 Nov), quadratic counts and local Betti numbers
               (toric_complete.py; inline when small, otherwise by shards), 4ti2 Markov bases along the filtration
               until the first run over 150 s (9 Nov 20:37).
  labels       ingredients only, so the thresholds can be set at analysis time without rerunning (19 Nov 12:32):
               trainability: each run's gap to the best final training loss over the restarts of its configuration
               (Gil-Fuster et al. 2025, Def. 1, the optimum estimated by the best restart);
               simulability: dim g and whether it finished (g-sim, Goh et al. 2025); whether the frustration graph of
               the circuit's Pauli terms is a line graph (free fermions, Chapman & Flammia 2020), for the generators
               alone and with the encoding's terms;
               dequantization by a named classical learner, trained on the same training set, test risk recorded:
               Gaussian-kernel ridge regression on the coefficients of M(x) (Huang et al. 2021) for every type, and for
               QUANTUM also local random Fourier features with l1-regularised regression (Lewis et al. 2024), which reads
               the Hamiltonian's parameters.
Outputs in LAYER0/results/dataset/: rows/<task>.json (scalars, one per problem, written as the steps finish),
arrays/<task>.npz (spectra, kernels at depth "at", curves), layer0/<task>.npz, commutant_cache/, run.log.
Run, from LAYER0/code:
      python3 dataset_run.py checks                  known-answer checks of this file (stop if one fails)
      python3 dataset_run.py run [--shard I/K]       every problem with index = I mod K not yet done
      python3 dataset_run.py one TASK
      python3 dataset_run.py retrain --list FILE [--shard I/K]   11 Dec: the listed problems retrained with RESTARTS
      python3 dataset_run.py phi [--list FILE] [--shard I/K]       11 Dec: the Φ step (phi_qntk.py) on rows already done
      python3 dataset_run.py budget                  toric cost per problem from the saved layer 0 (core-hours)
      python3 dataset_run.py large                   the problems whose layer 0 needs a large-memory node; on such a node:
      DALAS_LARGE_NODE=1 python3 dataset_run.py one TASK   (persistence_large.py: the barcode without gudhi)
      python3 dataset_run.py assemble                one CSV of every row, with the toric summaries merged
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one core per job; the cluster gives parallelism across jobs

import contextlib
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                                    # noqa: E402
import toric_complete as TC                                             # noqa: E402
from expA_circuits import LR, BETA1, BETA2, EPS, STEPS, STARTS          # noqa: E402  (experiment A's settings)
from expA_compare import convergence, alignment, mantel                 # noqa: E402  (17 Nov definitions)

OUT = Path(os.environ["DALAS_OUT"]) if os.environ.get("DALAS_OUT") else HERE.parent / "results" / "dataset"   # 2 Dec: phase II -> results/phase2
RESTARTS = 5               # training runs per configuration (2 Dec: 5, as READINGS_LOCKED.md; phase I ran 2 on 20 Nov for the rental budget)
PRESHEAF_DRAWS = 100       # random-angle draws averaged in the presheaf (20 Nov, budget; experiment A used 500)
STARTS = 100               # random starts for the variances (20 Nov, budget; experiment A used 500): the relative
                           # standard error of a variance from s Gaussian samples is sqrt(2/(s-1)), 14 % at 100
CECH_MAX = int(os.environ.get("DALAS_CECH_MAX", 300))  # above: persistence_large.py instead of gudhi
JOB_MEM_GB = float(os.environ.get("DALAS_JOB_MEM_GB", 4))  # above this for the triangle values: a large-memory node
CAP = 3600.0               # seconds for each step that can grow without bound (dim g, Krylov, QFIM saturation)
TORIC_INLINE_PAIRS = 3e7   # pairs of connections computed per problem (20 Nov, budget: about 2 minutes); above, a 1/K sample
US_PER_PAIR = 4.0          # measured on 3-SAT n=6 at r* (19 Nov): 2.9 to 4.8 microseconds per pair
MARKOV_CAP = 150.0         # seconds; the 4ti2 run that exceeds it stops the filtration (9 Nov 20:37)
MARKOV_PREFIX = 20000      # large problems: 4ti2 gets the simplices up to the value of the 20 000th edge


USE_GPU = os.environ.get("DALAS_GPU", "0") == "1"   # 2 Dec: training, variance runs and presheaf draws on the GPU
if USE_GPU:
    import gpu_circuit as G                                             # noqa: E402


AUDIT = os.environ.get("DALAS_AUDIT", "0") == "1"   # 18 Dec: the audit's rerun (behaviour of the fixed observable at depth
                                                     # "at" only, no presheaf; the trained observable by behaviour_vp)


def task_seed(task: str) -> int:
    """18 Dec (audit): a seed of the task's own, so that problems with the same (L, k) do not share starting points."""
    return int(hashlib.sha1(task.encode()).hexdigest()[:8], 16)


GPU_LOCK = Path(os.environ.get("DALAS_GPU_LOCK", f"/tmp/{os.environ.get('USER', 'dalas')}/gpu.lock"))


@contextlib.contextmanager
def gpu_session(circ, double=None):
    """WHAT: the GPU form of the circuit (gpu_circuit.TCircuit) while this process holds the machine's card, when
    DALAS_GPU=1; None without DALAS_GPU, and None with a log line when a generator's eigenvectors do not fit on the card
    (that step then runs on the CPU, unchanged). HOW: an exclusive lock on GPU_LOCK (fcntl), released with the memory."""
    if not USE_GPU:
        yield None
        return
    import fcntl
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        tc = None
        try:
            try:
                tc = G.TCircuit(circ) if double is None else G.TCircuit(circ, double=double)   # 11 Dec: Φ in double
            except G.NoGPUForm as e:
                log(f"no GPU form ({e}); CPU path for this step")
            yield tc
        finally:
            tc = None
            if G.torch.cuda.is_available():
                G.torch.cuda.empty_cache()
            fcntl.flock(lf, fcntl.LOCK_UN)


class Deferred(Exception):
    """A step that cannot run yet (no layer 0, or a large problem outside a large-memory node); a later run redoes it."""
if os.environ.get("DATASET_SMOKE"):          # smoke test of the driver only (tiny settings, results not to be used)
    RESTARTS, PRESHEAF_DRAWS, STEPS, STARTS, CAP, MARKOV_CAP = 2, 3, 20, 20, 60.0, 5.0
    OUT = HERE.parent / "results" / "dataset_smoke"


def safe(task: str) -> str:
    return task.replace(":", "_").replace(" ", "_").replace("/", "_")


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ================================================================ label ingredients
def frustration_is_line_graph(strings: list) -> bool:
    """WHAT: whether the frustration graph (one vertex per Pauli string, an edge when two anticommute) is a line graph;
    then the strings have a free-fermion description (Chapman & Flammia, Quantum 4, 278, 2020). HOW: networkx's
    inverse_line_graph (Roussopoulos's algorithm) raises when the graph is not a line graph."""
    import networkx as nx
    strings = sorted(set(strings))
    G = nx.Graph()
    G.add_nodes_from(range(len(strings)))
    for a in range(len(strings)):
        for b in range(a + 1, len(strings)):
            if not P.commute(strings[a], strings[b]):
                G.add_edge(a, b)
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])  # isolated strings commute with all: free
    if G.number_of_nodes() == 0:
        return True
    try:
        for comp in nx.connected_components(G):
            nx.inverse_line_graph(G.subgraph(comp).copy())
        return True
    except nx.NetworkXError:
        return False


def wiring_connected(pauli: dict, n: int) -> bool:
    """WHAT: whether the wiring of M(x) joins every pair of qubits by a path."""
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components
    rows, cols = [], []
    for s in pauli:
        sup = P.support_of(s)
        for a in sup:
            for b in sup:
                if a != b:
                    rows.append(a)
                    cols.append(b)
    A = sps.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(A, directed=False)[0] == 1


def coefficient_matrix(paulis: list) -> tuple:
    """WHAT: the inputs as vectors: the coefficient of every Pauli string that occurs in some M(x)."""
    keys = sorted({s for p in paulis for s in p})
    X = np.array([[p.get(s, 0.0) for s in keys] for p in paulis], float)
    return X, keys


def kernel_ridge(Xtr, ytr, Xte, yte, seed=0) -> dict:
    """WHAT: Gaussian-kernel ridge regression on the inputs' coefficients, hyperparameters by 5-fold cross-validation
    on the training set (the classical baseline of Huang et al., Nat. Commun. 12, 2631, 2021).
    18 Dec 2026 (audit): the standardisation is part of the model, fitted inside each fold (scikit-learn Pipeline), so no
    held-out fold contributes to the scaling used to score it; the final model refits scaler and ridge on all of TRAIN,
    as before. The returned alpha and gamma keep their meaning (gamma on the standardised coefficients)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    dim = max(1, Xtr.shape[1])
    pipe = Pipeline([("scale", StandardScaler()), ("krr", KernelRidge(kernel="rbf"))])
    grid = {"krr__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "krr__gamma": [g / dim for g in (0.01, 0.1, 1.0, 10.0)]}
    cv = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=seed), scoring="neg_mean_squared_error").fit(Xtr, ytr)
    prm = {"alpha": cv.best_params_["krr__alpha"], "gamma": cv.best_params_["krr__gamma"]}
    return metrics(cv.predict(Xte), yte) | {"params": prm, "pred_test": [float(v) for v in cv.predict(Xte)],
                                            "scaler": "inside the folds (18 Dec)"}


def lewis_features(paulis: list, n: int, delta: int, R: int, gamma: float, rng, chain) -> np.ndarray:
    """WHAT: Lewis et al. 2024's feature map: for each qubit k, the coefficients of the terms whose support lies within
    wiring distance delta of k, mapped by R random Fourier features (cos and sin of omega . v, omega ~ N(0, gamma^2 I)),
    concatenated over k. The neighbourhood uses the wiring of all the inputs' terms."""
    keys = sorted({s for p in paulis for s in p})
    W = P.wiring_distance({s: 1.0 for s in keys}, n)
    feats = []
    for k in range(n):
        local = [j for j, s in enumerate(keys) if all(W[k, q] <= delta for q in P.support_of(s))]
        if not local:
            continue
        V = np.array([[p.get(keys[j], 0.0) for j in local] for p in paulis], float)
        om = rng.normal(0.0, gamma, size=(len(local), R))
        Z = V @ om
        feats += [np.cos(Z), np.sin(Z)]
    return np.hstack(feats) if feats else np.zeros((len(paulis), 1))


def lewis_learner(p_tr, ytr, p_te, yte, n, chain, seed=0) -> dict:
    """WHAT: Lewis, Huang, Tran, Lehner, Kueng & Preskill (Nat. Commun. 15, 895, 2024): local random Fourier features of
    the Hamiltonian's parameters and l1-regularised regression; (delta, gamma) chosen by 5-fold cross-validation."""
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import cross_val_score, KFold
    best, best_score = None, -np.inf
    for delta in (0, 1, 2):
        for gamma in (0.25, 0.5, 1.0, 2.0):
            rng = np.random.default_rng(seed)
            F = lewis_features(p_tr + p_te, n, delta, 20, gamma, rng, chain)
            Ftr = F[:len(p_tr)]
            model = LassoCV(cv=KFold(5, shuffle=True, random_state=seed), max_iter=20000)
            score = np.mean(cross_val_score(model, Ftr, ytr, cv=KFold(5, shuffle=True, random_state=seed + 1),
                                            scoring="neg_mean_squared_error"))
            if score > best_score:
                best, best_score = (delta, gamma, F), score
    delta, gamma, F = best
    model = LassoCV(cv=KFold(5, shuffle=True, random_state=seed), max_iter=20000).fit(F[:len(p_tr)], ytr)
    return metrics(model.predict(F[len(p_tr):]), yte) | {"params": {"delta": delta, "gamma": gamma}}


def metrics(pred, y) -> dict:
    out = {"test_mse": float(np.mean((pred - y) ** 2))}
    if set(np.unique(y)) <= {-1.0, 1.0}:
        out["test_acc"] = float(np.mean(np.where(pred > 0, 1, -1) == y))
    return out


# ================================================================ training
def train(circ, psi_tr, y_tr, psi_te, y_te, L, w_fixed, rng) -> dict:
    """WHAT: experiment A's training for any circuit: Adam (Kingma & Ba 2015) on the angles (and on the weights for the
    trained observable), angles and trained weights started uniformly in [0, 2 pi)."""
    k = circ.k
    params = [rng.uniform(0, 2 * math.pi, size=(L, k)),
              rng.uniform(0, 2 * math.pi, size=k) if w_fixed is None else np.array(w_fixed, float)]
    m = [np.zeros_like(q) for q in params]
    v = [np.zeros_like(q) for q in params]
    curve = []
    for t in range(1, STEPS + 1):
        loss, g, gw, _ = circ.loss_and_grad(psi_tr, y_tr, params[0], params[1])
        curve.append(loss)
        grads = [g, gw if w_fixed is None else np.zeros(k)]
        for j in range(2):
            m[j] = BETA1 * m[j] + (1 - BETA1) * grads[j]
            v[j] = BETA2 * v[j] + (1 - BETA2) * grads[j] ** 2
            params[j] = params[j] - LR * (m[j] / (1 - BETA1 ** t)) / (np.sqrt(v[j] / (1 - BETA2 ** t)) + EPS)
    final, _, _, f_tr = circ.loss_and_grad(psi_tr, y_tr, params[0], params[1])
    curve.append(final)
    f_te = params[1] @ circ.outputs(circ.run(psi_te, params[0]))
    t90, rate = convergence(curve)
    out = {"final_loss": float(final), "test_loss": float(np.mean((f_te - y_te) ** 2)), "t90": t90, "rate": rate,
           "curve": np.array(curve), "angles": params[0], "w": params[1]}
    if set(np.unique(y_tr)) <= {-1.0, 1.0}:
        out["train_acc"] = float(np.mean(np.where(f_tr > 0, 1, -1) == y_tr))
        out["test_acc"] = float(np.mean(np.where(f_te > 0, 1, -1) == y_te))
    return out


def variance(circ, psi_tr, y_tr, L, w_fixed, rng) -> dict:
    """WHAT: experiment A's variance: over STARTS random starts, Var dL/d(first angle) and mean over inputs of Var f."""
    g1, F = [], []
    for _ in range(STARTS):
        ang = rng.uniform(0, 2 * math.pi, size=(L, circ.k))
        w = rng.uniform(0, 2 * math.pi, size=circ.k) if w_fixed is None else w_fixed
        _, g, _, f = circ.loss_and_grad(psi_tr, y_tr, ang, w)
        g1.append(g[0, 0])
        F.append(f)
    return {"var_grad_first": float(np.var(g1)), "mean_var_f": float(np.mean(np.var(np.array(F), axis=0)))}


# ================================================================ one problem
def _fgw_rows(args):
    c, wir, sc, rows = args
    N = len(wir)
    return [(i, [P.fgw_pair(c, wir, i, j, sc) for j in range(i + 1, N)]) for i in rows]


def parallel_distance(c: dict, wir: list, sc: tuple) -> np.ndarray:
    """WHAT: pipeline.distance_matrix over every core of the node (the same pairs, the same function)."""
    from concurrent.futures import ProcessPoolExecutor
    N = len(wir)
    workers = os.cpu_count() or 1
    chunks = [list(range(s, N, workers * 4)) for s in range(workers * 4)]
    D = np.zeros((N, N))
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_fgw_rows, [(c, wir, sc, ch) for ch in chunks if ch]):
            for i, vals in part:
                D[i, i + 1:] = vals
                D[i + 1:, i] = vals
    return D


class Row:
    """The JSON row of one problem, saved after every step."""

    def __init__(self, task):
        self.path = OUT / "rows" / f"{safe(task)}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.r = json.loads(self.path.read_text()) if self.path.exists() else {"task_id": task, "status": {}}
        self.arrays = {}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(jsonable(self.r), indent=0))
        tmp.replace(self.path)

    def step(self, name, fn):
        if self.r["status"].get(name) == "ok":
            return
        t0 = time.time()
        try:
            fn()
            self.r["status"][name] = "ok"
        except Deferred as e:                                    # waits for a later run
            self.r["status"][name] = f"deferred: {e}"
        except Exception as e:                                   # recorded, the other steps go on
            self.r["status"][name] = f"error: {type(e).__name__}: {e}"
            log(f"{self.r['task_id']} {name}: {traceback.format_exc(limit=3)}")
        self.r.setdefault("seconds", {})[name] = round(time.time() - t0, 1)
        self.save()


def run_one(task: str) -> None:
    row = Row(task)
    if row.r.get("done"):
        return
    R = row.r
    t_start = time.time()
    d = P.load_problem(task)
    n = d["n"]
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    N = len(tr)
    R.update({"type": d["type"], "group": d["group"], "n": n, "N_train": N, "N_test": len(te), "chain": d["chain"]})
    if d.get("coef_scale") is not None:            # 18 Dec (audit): COVARIANCE's coefficients rescaled (pipeline.load_problem)
        R["coef_scale"] = d["coef_scale"]
    st_tr, st_te = P.encode(d, tr), P.encode(d, te)
    y_tr, y_te = d["y"][tr].astype(float), d["y"][te].astype(float)
    box = {}
    arr_path = OUT / "arrays" / f"{safe(task)}.npz"
    arr_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(np.load(arr_path, allow_pickle=True)) if arr_path.exists() else {}

    # ---------------- layer 0
    def layer0():
        R["wiring_unjoined_inputs"] = int(sum(not wiring_connected(d["paulis"][i], n) for i in tr))
        need_gb = 8 * N ** 3 / 6 / 1e9                      # the triangle values of persistence_large
        if N > CECH_MAX and need_gb > JOB_MEM_GB and not os.environ.get("DALAS_LARGE_NODE"):
            raise Deferred(f"large N ({N} > {CECH_MAX}): run this problem on a large-memory node with "
                           f"DALAS_LARGE_NODE=1 (about {need_gb:.0f} GB for the triangle values)")
        c = P.content(d, tr, st_tr)
        sc = P.content_scales(c["blochs"], c["V"])
        wir = [P.wiring_distance(d["paulis"][i], n) for i in tr]
        D = parallel_distance(c, wir, sc) if N > CECH_MAX else P.distance_matrix(c, wir, sc)
        R["fgw_zero_pairs"] = int(np.sum(np.triu(D <= 1e-12, 1)))
        if N > CECH_MAX:
            import persistence_large as PL
            bc = PL.barcode(D, log=log)
            iv0, iv1 = bc["iv0"], bc["iv1"]
            r, end, length, nxt = P.optimal_radius(iv0, iv1)
            l0 = PL.layer0(bc["E"], bc["T"], N, r)
            # the beginning of the filtration, for 4ti2 (it stops long before r*): every simplex up to the value of the
            # MARKOV_PREFIX-th edge
            cap = float(np.sort(bc["E"])[min(MARKOV_PREFIX, len(bc["E"])) - 1])
            pre = PL.layer0(bc["E"], bc["T"], N, cap)
            box["prefix"] = sorted([(v, s) for s, v in pre["edges"].items()] + [(v, s) for s, v in pre["triangles"].items()])
            R["persistence_large"] = {k_: bc[k_] for k_ in ("seconds", "columns", "apparent", "reduced_by_addition")}
            del bc
        else:
            stree = P.intrinsic_cech(D)
            r, end, length, nxt = P.radius_of(stree)
            l0 = P.layer0_at_radius(stree, r)
            iv0 = stree.persistence_intervals_in_dimension(0)
            iv1 = stree.persistence_intervals_in_dimension(1)
            box["prefix"] = sorted((v, tuple(s)) for s, v in stree.get_filtration() if len(s) in (2, 3))
        alive = lambda iv: int(sum(1 for b, e in iv if b <= r + 1e-12 and (not math.isfinite(e) or e > r + 1e-12)))
        conns = sorted(l0["edges"]) + sorted(l0["triangles"])
        R.update({"r_star": r, "r_star_interval_end": end, "r_star_interval_length": length, "next_longest": nxt,
                  "b0_at_r_star": alive(iv0), "b1_at_r_star": alive(iv1), "layer0_edges": len(l0["edges"]),
                  "layer0_triangles": len(l0["triangles"]), "bars_dim0": len(iv0), "bars_dim1": len(iv1),
                  "connectivity_radius": float(max([e for _, e in iv0 if math.isfinite(e)], default=0.0))})
        C = np.full((len(conns), 3), -1, dtype=np.int16 if N < 32000 else np.int32)
        vals = np.empty(len(conns))
        for j, cc in enumerate(conns):
            C[j, :len(cc)] = cc
            vals[j] = l0["edges"][cc] if len(cc) == 2 else l0["triangles"][cc]
        np.savez_compressed(OUT / "layer0" / f"{safe(task)}.npz", D=D, N=N, conns=C, values=vals, r_star=r)
        box.update({"D": D, "l0": l0, "conns": conns})
    (OUT / "layer0").mkdir(parents=True, exist_ok=True)
    row.step("layer0", layer0)
    if "D" not in box and row.r["status"].get("layer0") == "ok":   # resumed run: reload layer 0 from its file
        z = np.load(OUT / "layer0" / f"{safe(task)}.npz")
        conns = [tuple(int(v) for v in cc if v >= 0) for cc in z["conns"]]
        l0 = {"edges": {}, "triangles": {}}
        for cc, v in zip(conns, z["values"]):
            l0["edges" if len(cc) == 2 else "triangles"][cc] = float(v)
        box.update({"D": z["D"], "l0": l0, "conns": conns})

    # ---------------- circuit
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    k = circ.k
    R["generators"] = [f"{name}({len(g)} terms)" for name, g in gens]

    def circuit():
        lb = P.lie_basis(gens, deadline=time.time() + CAP)
        kd = P.krylov_dim(circ, st_tr[:, :2], deadline=time.time() + CAP)
        bound = 2 * kd["dim"] - 2 if kd["finished"] else None
        if lb["finished"]:
            bound = lb["dim"] if bound is None else min(bound, lb["dim"])
        rng = np.random.default_rng(1)
        sats = [P.qfim_saturation(circ, st_tr[:, j], rng, deadline=time.time() + CAP, bound=bound) for j in range(2)]
        Rk = max(s["rank"] for s in sats)
        dep = P.depths_from_rank(Rk, k)
        R.update({"dim_g": lb["dim"], "dim_g_finished": lb["finished"], "krylov_dim": kd["dim"],
                  "krylov_finished": kd["finished"], "qfim_rank": Rk, "qfim_finished": all(s["finished"] for s in sats),
                  "depths": dep})
        box["lb"] = lb
    row.step("circuit", circuit)
    dep = R.get("depths")
    if dep is None:
        R["done"] = False
        row.save()
        return

    # ---------------- behaviour
    obs = P.observables(k)

    gpu = {"tc": None}                             # the GPU form during a GPU step (gpu_step), else None: CPU path

    def gpu_step(fn):
        """WHAT: fn run with the card held by this process alone (a lock file shared by the workers of one machine),
        the circuit's GPU form built inside and freed after, so several CPU workers share one card (2 Dec)."""
        def wrapped():
            with gpu_session(circ) as tc_:
                gpu["tc"] = tc_
                if fn.__name__ == "behaviour":
                    R["behaviour_device"] = "cpu" if tc_ is None else \
                        f"{tc_.dev}, {'complex128' if tc_.cdtype == G.torch.complex128 else 'complex64'}"
                try:
                    fn()
                finally:
                    gpu["tc"] = None
        return wrapped

    # 18 Dec (audit): with DALAS_AUDIT=1 only the fixed observable at depth "at" is trained here (the barren-plateau
    # reading and the floor check need it); the trained observable is trained by behaviour_vp (readout_vp.py).
    obs_used = [(oi, oname, wv) for oi, (oname, wv) in enumerate(obs.items()) if not AUDIT or oname == "fixed"]
    labs_used = [(di, lab) for di, lab in enumerate(("below", "at", "above")) if not AUDIT or lab == "at"]

    def behaviour():
        tc = gpu["tc"]
        res = {}
        gpu_runs = {}
        if tc is not None:                         # every observable and restart of one depth in one batch, same seeds
            for di, lab in labs_used:
                cf = [(wv, np.random.default_rng([oi, di, rs, 0])) for oi, _, wv in obs_used for rs in range(RESTARTS)]
                outs = G.train_batch(tc, st_tr, y_tr, st_te, y_te, dep[lab], cf, STEPS)
                for j, o in enumerate(outs):
                    gpu_runs[(obs_used[j // RESTARTS][0], di, j % RESTARTS)] = o
        for oi, oname, wv in obs_used:
            for di, lab in labs_used:
                L = dep[lab]
                runs = []
                for rs in range(RESTARTS):
                    if tc is not None:
                        tr_res = gpu_runs[(oi, di, rs)]
                    else:
                        tr_res = train(circ, st_tr, y_tr, st_te, y_te, L, wv, np.random.default_rng([oi, di, rs, 0]))
                    arrays[f"curve_{oname}_{lab}_{rs}"] = tr_res.pop("curve").astype(np.float32)
                    arrays[f"angles_{oname}_{lab}_{rs}"] = tr_res.pop("angles")
                    arrays[f"w_{oname}_{lab}_{rs}"] = tr_res.pop("w")
                    runs.append(tr_res)
                best = min(r["final_loss"] for r in runs)
                for r_ in runs:
                    r_["gap_to_best"] = r_["final_loss"] - best
                if tc is not None:
                    var = G.variance_batch(tc, st_tr, y_tr, L, wv, np.random.default_rng([oi, di, 99]), STARTS)
                else:
                    var = variance(circ, st_tr, y_tr, L, wv, np.random.default_rng([oi, di, 99]))
                res[f"{oname}|{lab}"] = {"L": L, "runs": runs, "best_final_loss": best, **var}
        R["behaviour"] = res
        np.savez_compressed(arr_path, **arrays)
    row.step("behaviour", gpu_step(behaviour))

    # ---------------- structure on the circuit side
    def purities():
        lb = box.get("lb") or P.lie_basis(gens, deadline=time.time() + CAP)
        if not lb["finished"]:
            R["purities"] = "dim g did not finish"
            return
        obs_p = [P.observable_pauli(gens, wv) for wv in obs.values() if wv is not None]
        pu = P.purities(lb["basis"], n, st_tr, obs_p)
        R["purity_states_mean"] = float(np.mean(pu["states"]))
        R["purity_states_std"] = float(np.std(pu["states"]))
        R["purity_observables"] = [float(x) for x in pu["observables"]]
        arrays["purity_states"] = pu["states"]
    row.step("purities", purities)

    def action():
        C = P.action_C(d, tr, gens)
        arrays["C"] = C
        R["C_mean"] = [float(x) for x in C.mean(axis=0)]
        R["C_std"] = [float(x) for x in C.std(axis=0)]
        box["C"] = C
    row.step("action_C", action)

    def commutant():
        sig = hashlib.sha1(json.dumps([n, sorted(sorted(g.items()) for _, g in gens)]).encode()).hexdigest()
        cache = OUT / "commutant_cache" / f"{sig}.json"
        if cache.exists():
            R["commutant"] = json.loads(cache.read_text())
            return
        cm = P.commutant_sbd_g(gens, n, np.random.default_rng(1))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(jsonable(cm)))
        tmp.replace(cache)
        R["commutant"] = cm
    row.step("commutant", commutant)

    def simulability():
        terms = sorted({s for _, g in gens for s in g})
        R["free_fermion_generators"] = frustration_is_line_graph(terms)
        if d["type"] in P.ENCODED:
            enc = sorted({s for i in tr for s in d["paulis"][i]})
            R["free_fermion_with_encoding"] = frustration_is_line_graph(terms + enc)
    row.step("simulability", simulability)

    def classical():
        p_tr = [d["paulis"][i] for i in tr]
        p_te = [d["paulis"][i] for i in te]
        X, _ = coefficient_matrix(p_tr + p_te)
        R["classical_krr"] = kernel_ridge(X[:N], y_tr, X[N:], y_te)
        if d["type"] == "QUANTUM":
            R["classical_lewis"] = lewis_learner(p_tr, y_tr, p_te, y_te, n, d["chain"])
    row.step("classical", classical)

    # ---------------- Connectome, presheaf, gluing (needs layer 0)
    def connectome_presheaf():
        tc = gpu["tc"]
        if "D" not in box:
            raise Deferred("no layer 0 yet")
        D, l0 = box["D"], box["l0"]
        C = box.get("C")
        if C is None:
            C = P.action_C(d, tr, gens)
        glue = {}
        rng = np.random.default_rng(7)
        for lab in (("at",) if AUDIT else ("below", "at", "above")):
            L = dep[lab]
            conns1 = P.layer1_connections(N, L, gens, d["type"] in P.ENCODED, C, "fixed")
            conns, weights, skipped = P.connectome_weights(D, l0, conns1, gens)
            thetas = {}
            for key, wts in weights.items():
                Lap = P.zhou_laplacian_sparse(N, conns, wts)   # 23 Nov: sparse, same matrix (checks)
                arrays[f"zhou_{key}_{lab}"] = np.linalg.eigvalsh(Lap).astype(np.float32)
                thetas[key] = np.eye(N) - Lap
            R.setdefault("readings_skipped", {})[lab] = skipped
            if AUDIT:                              # 18 Dec: the Connectome's spectra only (the gluing test is no reading)
                continue
            # presheaf at random angles: mean over draws
            if tc is not None:                     # the same draws, from the same generator, in the same order
                Kr = G.presheaf_mean(tc, st_tr, d, [rng.uniform(0, 2 * math.pi, size=(L, k)) for _ in range(PRESHEAF_DRAWS)])
            else:
                Kr = None
                for _ in range(PRESHEAF_DRAWS):
                    out = circ.run(st_tr, rng.uniform(0, 2 * math.pi, size=(L, k)))
                    Kd = P.presheaf_kernels(out, d)
                    Kr = Kd if Kr is None else {s: Kr[s] + Kd[s] for s in Kr}
                Kr = {s: v / PRESHEAF_DRAWS for s, v in Kr.items()}
            kernels = {"random": Kr}
            for oname in obs:
                a = arrays.get(f"angles_{oname}_{lab}_0")
                if a is None:
                    continue
                best_rs = int(np.argmin([r_["final_loss"] for r_ in R["behaviour"][f"{oname}|{lab}"]["runs"]]))
                a_best = arrays[f"angles_{oname}_{lab}_{best_rs}"]
                kernels[f"trained_{oname}"] = (G.presheaf_mean(tc, st_tr, d, [a_best]) if tc is not None
                                               else P.presheaf_kernels(circ.run(st_tr, a_best), d))
            for kname, Ks in kernels.items():
                for sname, K in Ks.items():
                    if lab == "at":
                        arrays[f"kernel_{kname}_{sname}"] = K.astype(np.float32)
                    for key, Th in thetas.items():
                        al = alignment(K, Th)
                        rho, p = mantel(K, Th, rng)
                        glue[f"{lab}|{kname}|{sname}|{key}"] = {"alignment": al, "mantel_r": rho, "mantel_p": p}
        R["gluing"] = glue
        np.savez_compressed(arr_path, **arrays)
    row.step("connectome_presheaf", gpu_step(connectome_presheaf))

    # ---------------- Φ, the training dynamics of the algorithm on its inputs (11 Dec 2026; phi_qntk.py; LOG.md 11 Dec)
    def phi():
        """K̄ (mean quantum neural tangent kernel over phi_qntk.DRAWS draws of the training's initialisation, depth
        "at", trained observable) and the readings phi_align, phi_floor, phi_logkappa, phi_sf, with Δ the Connectome's
        Zhou Laplacian built exactly as readings_fix.zc_gap_agg builds it. In double precision on the card, so that the
        rank cut-off of phi_floor (eps N lambda_max) sees K̄'s null space."""
        import phi_qntk as Q
        if "D" not in box:
            raise Deferred("no layer 0 yet")
        L = dep["at"]
        C_ = box.get("C")
        if C_ is None:
            C_ = P.action_C(d, tr, gens)
        conns1 = P.layer1_connections(N, L, gens, d["type"] in P.ENCODED, C_, "fixed")
        conns, weights, _ = P.connectome_weights(box["D"], box["l0"], conns1, gens)
        keys = [k_ for k_ in weights if k_.startswith("C_")]
        Lap = P.zhou_laplacian_sparse(N, conns, np.sum([weights[k_] for k_ in keys], axis=0)) if keys else None
        with gpu_session(circ, double=True) as tc:
            Gs = Q.qntk_groups(circ, st_tr, L, tc)
        out = Q.readings_with_se(Gs, y_tr, Lap)
        out.update({"draws": Q.DRAWS, "groups": Q.GROUPS, "seed": Q.PHI_SEED, "depth": L, "n_action_readings": len(keys)})
        R["phi"] = out
        arrays["phi_Kbar"] = (Gs.sum(axis=0) / Q.DRAWS).astype(np.float32)
        np.savez_compressed(arr_path, **arrays)
    if not AUDIT:                                  # 18 Dec: under the audit Φ is phi_vp (the readout of the training)
        row.step("phi", phi)

    # ---------------- 18 Dec 2026 (audit): the trained observable with its readout solved (readout_vp.py)
    def behaviour_vp():
        """The trained observable at depth "at": RESTARTS restarts of readout_vp.train_vp (Adam on the angles, readout
        solved at every step), seeds of the task's own; then the circuit tuned as kernel ridge is (readout_vp.cv_select:
        5-fold CV on TRAIN over the number of steps and the readout ridge, one training per fold, the same start in
        every fold); the comparison learner = each restart's angles at the chosen step with the chosen ridge, the restart
        of least training loss. Stores its per-input TEST predictions for the Diebold-Mariano test."""
        import readout_vp as V
        L = dep["at"]
        ts = task_seed(task)
        folds = V.folds_of(N)
        with gpu_session(circ) as tc:
            if tc is not None:
                runs = V.train_vp_batch(tc, st_tr, y_tr, st_te, y_te, L, [np.random.default_rng([ts, 1, rs, 0]) for rs in range(RESTARTS)])
                fck = [V.train_vp_batch(tc, st_tr[:, a], y_tr[a], st_tr[:, b], y_tr[b], L, [np.random.default_rng([ts, 1, 0, 0])])[0]["ckpt"]
                       for a, b in folds]

                def outs(psi, ang):
                    return tc.outputs(tc.run(tc.states(psi, 1), G.torch.as_tensor(ang[None], device=tc.dev)))[0].cpu().numpy().astype(float)
            else:
                runs = [V.train_vp(circ, st_tr, y_tr, st_te, y_te, L, np.random.default_rng([ts, 1, rs, 0])) for rs in range(RESTARTS)]
                fck = [V.train_vp(circ, st_tr[:, a], y_tr[a], st_tr[:, b], y_tr[b], L, np.random.default_rng([ts, 1, 0, 0]))["ckpt"]
                       for a, b in folds]

                def outs(psi, ang):
                    return circ.outputs(circ.run(psi, ang))
            sel = V.cv_select(fck, lambda idx, ang: outs(st_tr[:, idx], ang), y_tr, folds)
            cand = []
            for r_ in runs:
                ang = r_["ckpt"][sel["step"]]
                Otr = outs(st_tr, ang)
                w = V.readout(Otr, y_tr, sel["ridge"])
                cand.append((float(np.mean((w @ Otr - y_tr) ** 2)), ang, w))
            kc = int(np.argmin([c_[0] for c_ in cand]))
            f_te = cand[kc][2] @ outs(st_te, cand[kc][1])
        best = min(r_["final_loss"] for r_ in runs)
        clean = []
        for rs, r_ in enumerate(runs):
            arrays[f"vp_curve_{rs}"] = r_.pop("curve").astype(np.float32)
            arrays[f"vp_angles_{rs}"] = r_.pop("angles")
            arrays[f"vp_w_{rs}"] = r_.pop("w")
            r_.pop("ckpt")
            r_["gap_to_best"] = r_["final_loss"] - best
            clean.append(r_)
        arrays["vp_cmp_f_te"] = f_te
        arrays["vp_cmp_angles"] = cand[kc][1]
        arrays["vp_cmp_w"] = cand[kc][2]
        cmp_ = {"restart": kc, "step": sel["step"], "ridge": sel["ridge"], "train_loss": cand[kc][0],
                "test_loss": float(np.mean((f_te - y_te) ** 2))}
        if set(np.unique(y_tr)) <= {-1.0, 1.0}:
            cmp_["test_acc"] = float(np.mean(np.where(f_te > 0, 1, -1) == y_te))
        R["behaviour_vp"] = {"trained|at": {"L": L, "runs": clean, "best_final_loss": best}, "cv": sel,
                             "comparison": cmp_, "seed": ts, "folds": V.FOLDS, "checkpoints": list(V.CHECKPOINTS),
                             "ridge_grid": list(V.RIDGE_GRID)}
        np.savez_compressed(arr_path, **arrays)

    def phi_vp():
        """Φ1-Φ4 (LOG.md 11 Dec, items 2-3) with the tangent kernel of the training actually run (18 Dec, Charbel):
        the Jacobian of the training outputs with respect to the angles, at the readout solved from the training data
        at each draw; the same number of draws, seeds of the task's own. Δ as in phi()."""
        import phi_qntk as Q
        if "D" not in box:
            raise Deferred("no layer 0 yet")
        L = dep["at"]
        C_ = box.get("C")
        if C_ is None:
            C_ = P.action_C(d, tr, gens)
        conns1 = P.layer1_connections(N, L, gens, d["type"] in P.ENCODED, C_, "fixed")
        conns, weights, _ = P.connectome_weights(box["D"], box["l0"], conns1, gens)
        keys = [k_ for k_ in weights if k_.startswith("C_")]
        Lap = P.zhou_laplacian_sparse(N, conns, np.sum([weights[k_] for k_ in keys], axis=0)) if keys else None
        with gpu_session(circ, double=True) as tc:
            Gs = Q.qntk_groups_vp(circ, st_tr, y_tr, L, tc, task_seed(task))
        out = Q.readings_with_se(Gs, y_tr, Lap)
        out.update({"draws": Q.DRAWS, "groups": Q.GROUPS, "seed": task_seed(task), "depth": L, "n_action_readings": len(keys),
                    "kernel": "angles at the solved readout (18 Dec)"})
        R["phi_vp"] = out
        arrays["phi_vp_Kbar"] = (Gs.sum(axis=0) / Q.DRAWS).astype(np.float32)
        np.savez_compressed(arr_path, **arrays)

    if AUDIT or os.environ.get("DALAS_VP") == "1":
        row.step("behaviour_vp", behaviour_vp)
        row.step("phi_vp", phi_vp)

    # ---------------- toric
    def toric():
        if "conns" not in box:
            raise Deferred("no layer 0 yet")
        conns = box["conns"]
        m = len(conns)
        pairs = m * (m + 1) / 2
        R["toric_pairs"] = pairs
        R["toric_core_hours_estimate"] = pairs * US_PER_PAIR / 3.6e9
        if pairs <= TORIC_INLINE_PAIRS:
            res = TC.run(conns, N)
            R["toric_summary"] = TC.summary(res["agg"], res["Q"])
            R["toric"] = "complete"
        else:
            # 20 Nov (budget): one shard of K, the multidegrees whose smallest factorisation starts at a connection
            # = 0 mod K, about 1/K of them; counts and sums scaled by K, maxima as observed (lower bounds)
            K = int(math.ceil(pairs / TORIC_INLINE_PAIRS))
            res = TC.run(conns, N, 0, K)
            s = TC.summary(res["agg"], res["Q"])
            R["toric_summary"] = {k_: (v * K if not k_.startswith("betti") or not k_.endswith(tuple(f"max_beta{i}" for i in (1, 2, 3))) else v)
                                  for k_, v in s.items()}
            R["toric"] = f"sampled: shard 0 of {K}, counts scaled by {K}"
    row.step("toric", toric)

    def markov():
        if "D" not in box:
            raise Deferred("no layer 0 yet")
        from toric_summaries import markov as run_markov, MARKOV
        if not Path(str(MARKOV)).exists() and not __import__("shutil").which(str(MARKOV)):
            raise Deferred("4ti2's markov is not installed here")
        simp = box.get("prefix")
        if simp is None:                                     # resumed run: rebuild the beginning of the filtration
            if N > CECH_MAX:
                raise Deferred("resumed large problem: rerun layer 0 for the 4ti2 prefix")
            st_ = P.intrinsic_cech(box["D"])
            simp = sorted((v, tuple(s)) for s, v in st_.get_filtration() if len(s) in (2, 3))
        g = tuple(range(N))
        present, out = [], []
        i = 0
        while i < len(simp):
            radius = simp[i][0]
            while i < len(simp) and simp[i][0] == radius:
                present.append(simp[i][1])
                i += 1
            res = run_markov(N, present + [g], MARKOV_CAP)
            out.append({"radius": radius, "connections": len(present) + 1, **res})
            if not res["finished"]:
                break
        R["markov_last_radius"] = out[-1]["radius"] if out else None
        R["markov_stopped"] = bool(out and not out[-1]["finished"])
        R["markov_reached_r_star"] = bool(out) and out[-1]["radius"] >= R.get("r_star", np.inf) - 1e-12
        arrays["markov"] = np.array(json.dumps(jsonable(out)))
        np.savez_compressed(arr_path, **arrays)
    row.step("markov", markov)

    R["done"] = all(v == "ok" for v in R["status"].values())
    R["total_seconds"] = round(time.time() - t_start, 1)
    row.save()
    waiting = [k_ for k_, v in R["status"].items() if v.startswith("deferred")]
    errors = [k_ for k_, v in R["status"].items() if v.startswith("error")]
    state = "done" if R["done"] else (f"errors in {errors}" if errors else f"waiting for a large-memory node: {waiting}")
    log(f"{task}: {state} ({R['total_seconds']} s)")


# ================================================================ redo of the COVARIANCE circuits (24 Nov 2026)
# Charbel's go at 20:37 (LOG.md, 23 Nov evening and 24 Nov): the COVARIANCE generators become one per term
# (pipeline.generators). Every step that depends on the circuit is recomputed; layer 0, the classical learners, the toric
# scan and the 4ti2 runs depend only on the inputs and are kept.
REDO_STEPS = ("circuit", "behaviour", "purities", "action_C", "commutant", "simulability", "connectome_presheaf")
REDO_KEYS = ("generators", "dim_g", "dim_g_finished", "krylov_dim", "krylov_finished", "qfim_rank", "qfim_finished",
             "depths", "behaviour", "purities", "purity_states_mean", "purity_states_std", "purity_observables",
             "C_mean", "C_std", "commutant", "free_fermion_generators", "free_fermion_with_encoding",
             "readings_skipped", "gluing", "done", "total_seconds")
REDO_FLAG = "redo_24nov"
KEEP_ARRAYS = ("markov",)          # the only array a kept step writes (layer 0 has its own file)


def covariance_tasks() -> list:
    """WHAT: the COVARIANCE problems of tasks(), in the same order."""
    import sqlite3
    db = sqlite3.connect(P.DATA / "harvest.sqlite")
    try:
        cov = {t for (t,) in db.execute("SELECT task_id FROM task WHERE problem_type = 'COVARIANCE'")}
    finally:
        db.close()
    return [t for t in tasks() if t in cov]


def reset_for_redo(task: str) -> bool:
    """WHAT: clear the circuit-dependent steps of one row, once (the flag makes a resumed redo keep its progress).
    The row's arrays keep only those of the kept steps. RETURNS whether the row was reset now."""
    row = Row(task)
    if row.r.get(REDO_FLAG):
        return False
    for st_ in REDO_STEPS:
        row.r["status"].pop(st_, None)
        row.r.get("seconds", {}).pop(st_, None)
    for k_ in REDO_KEYS:
        row.r.pop(k_, None)
    row.r[REDO_FLAG] = "per-term COVARIANCE generators: circuit-dependent steps recomputed"
    arr_path = OUT / "arrays" / f"{safe(task)}.npz"
    if arr_path.exists():
        z = np.load(arr_path, allow_pickle=True)
        keep = {k_: z[k_] for k_ in z.files if k_ in KEEP_ARRAYS}
        np.savez_compressed(arr_path, **keep)
    row.save()
    return True


# ================================================================ phase I retrained with 5 restarts (11 Dec 2026)
# Charbel's decision of 2 Dec (09:39): phase I, run with 2 restarts on 20 Nov for the rental budget, is retrained with
# the 5 restarts of READINGS_LOCKED.md; go for the launch on 11 Dec (14:26). Only the training (behaviour) and the step
# that reads the trained angles (connectome_presheaf: the kernel at the best restart, the gluing test) are recomputed;
# layer 0, the circuit, dim g, the structure steps, the classical learners, the toric scan and 4ti2 do not depend on the
# number of restarts and are kept.
RETRAIN_STEPS = ("behaviour", "connectome_presheaf")
RETRAIN_KEYS = ("behaviour", "behaviour_device", "gluing", "readings_skipped", "done", "total_seconds")
RETRAIN_FLAG = "retrain_11dec"
RETRAIN_ARRAYS = ("curve_", "angles_", "w_", "kernel_", "zhou_")   # the arrays written by the two steps


def reset_for_retrain(task: str) -> bool:
    """WHAT: clear the two restart-dependent steps of one row, once (the flag makes a resumed retrain keep its progress);
    the row's arrays lose only those the two steps write. RETURNS whether the row was reset now."""
    row = Row(task)
    if row.r.get(RETRAIN_FLAG):
        return False
    for st_ in RETRAIN_STEPS:
        row.r["status"].pop(st_, None)
        row.r.get("seconds", {}).pop(st_, None)
    for k_ in RETRAIN_KEYS:
        row.r.pop(k_, None)
    row.r[RETRAIN_FLAG] = f"behaviour and connectome_presheaf recomputed with {RESTARTS} restarts"
    arr_path = OUT / "arrays" / f"{safe(task)}.npz"
    if arr_path.exists():
        z = np.load(arr_path, allow_pickle=True)
        keep = {k_: z[k_] for k_ in z.files if not k_.startswith(RETRAIN_ARRAYS)}
        np.savez_compressed(arr_path, **keep)
    row.save()
    return True


# ================================================================ driver
def tasks() -> list:
    import sqlite3
    db = sqlite3.connect(P.DATA / "harvest.sqlite")
    try:
        nmax = int(os.environ.get("DALAS_NMAX", 0))          # 20 Nov: phase 1 = the problems with n <= 8
        nmin = int(os.environ.get("DALAS_NMIN", 0))          # 2 Dec: phase II = 9 <= n <= 11 (n = 12 decided later)
        rows = db.execute("SELECT task_id, n_qubits FROM task ORDER BY n_qubits, task_id").fetchall()
        out = [(int(nq), t) for t, nq in rows if (not nmax or int(nq) <= nmax) and int(nq) >= nmin]
        if nmin:                                              # phase II: largest n first, so the long problems start
            out.sort(key=lambda x: (-x[0], x[1]))            # early and the shards end together (Graham 1969)
        return [t for _, t in out]
    finally:
        db.close()


def budget() -> None:
    """WHAT: the toric cost of every problem with a saved layer 0 (pairs of connections, core-hours at US_PER_PAIR)."""
    rows = []
    for f in sorted((OUT / "layer0").glob("*.npz")):
        z = np.load(f)
        m = int((z["conns"][:, 0] >= 0).sum()) if z["conns"].size else 0
        rows.append((f.stem, m, m * (m + 1) / 2 * US_PER_PAIR / 3.6e9))
    rows.sort(key=lambda r: -r[2])
    tot = sum(r[2] for r in rows)
    print(f"{len(rows)} problems, toric total {tot:.1f} core-hours; shards needed where pairs > {TORIC_INLINE_PAIRS:.0e}")
    for name, m, h in rows[:40]:
        print(f"  {name}: {m} connections, {h:.1f} core-hours")


def assemble() -> None:
    """WHAT: one CSV, one row per problem: the scalars of every row, flattened, and the toric summaries merged."""
    import pandas as pd
    flat = []
    for f in sorted((OUT / "rows").glob("*.json")):
        r = json.loads(f.read_text())
        tc = HERE.parent / "results" / "toric_complete" / f.stem / "summary.json"
        if tc.exists():
            r["toric_summary"] = json.loads(tc.read_text())
        flat.append(pd.json_normalize(r, sep=".").iloc[0].to_dict())
    pd.DataFrame(flat).to_csv(OUT / "dataset.csv", index=False)
    print(f"{len(flat)} rows -> {OUT / 'dataset.csv'}")


def checks() -> list:
    """Known answers: periodic TFIM terms (ring of ZZ and X) have a cycle as frustration graph, a line graph (TFIM is
    free fermions); the Heisenberg chain's terms do not (it is interacting); training reproduces expA_circuits.train on
    periodic TFIM n=4 (same seed, same start, fixed observable): same final loss within 1e-9; the classical learners
    recover y = sin(x1) + x2 on a toy (test MSE < 0.05) and TFIM's labels from h (test accuracy >= 0.9)."""
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok), "detail": str(detail)})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    # 24 Nov: the redo of the COVARIANCE circuits clears exactly the circuit-dependent steps, once
    import tempfile
    global OUT
    saved_out = OUT
    with tempfile.TemporaryDirectory() as tmp:
        OUT = Path(tmp)
        task = "TEST:fake:n=4"
        r = Row(task)
        r.r["status"] = {s_: "ok" for s_ in ("layer0", "classical", "toric", "markov") + REDO_STEPS}
        r.r.update({"done": True, "dim_g": 6, "behaviour": {"x": 1}, "toric_summary": {"q": 3}, "classical_krr": {"m": 1},
                    "r_star": 0.5})
        r.save()
        (OUT / "arrays").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "arrays" / f"{safe(task)}.npz", markov=np.array("[]"), C=np.ones(3),
                            curve_G0_at_0=np.ones(4))
        first = reset_for_redo(task)
        after = Row(task).r
        z = np.load(OUT / "arrays" / f"{safe(task)}.npz", allow_pickle=True)
        ok = (first and set(after["status"]) == {"layer0", "classical", "toric", "markov"}
              and "done" not in after and "dim_g" not in after and "behaviour" not in after
              and after["toric_summary"] == {"q": 3} and after["classical_krr"] == {"m": 1} and after["r_star"] == 0.5
              and set(z.files) == {"markov"} and after.get(REDO_FLAG))
        r2 = Row(task)
        r2.r["status"]["circuit"] = "ok"
        r2.save()
        second = reset_for_redo(task)
        ok = ok and not second and Row(task).r["status"].get("circuit") == "ok"
        add("redo: clears the 7 circuit steps and their results, keeps layer 0 / classical / toric / 4ti2, once", ok)
        # 11 Dec: the retrain clears exactly the two restart-dependent steps, their keys and arrays, once
        task = "TEST:fake2:n=4"
        r = Row(task)
        kept_steps = ("layer0", "circuit", "purities", "action_C", "commutant", "simulability", "classical", "toric",
                      "markov")
        r.r["status"] = {s_: "ok" for s_ in kept_steps + RETRAIN_STEPS}
        r.r.update({"done": True, "dim_g": 6, "depths": {"at": 3}, "behaviour": {"x": 1}, "gluing": {"g": 1},
                    "C_mean": [1.0], "toric_summary": {"q": 3}})
        r.save()
        np.savez_compressed(OUT / "arrays" / f"{safe(task)}.npz", markov=np.array("[]"), C=np.ones(3),
                            purity_states=np.ones(2), curve_G0_at_0=np.ones(4), angles_G0_at_1=np.ones(2),
                            w_G0_at_0=np.ones(1), kernel_random_q0=np.ones(1), zhou_k_at=np.ones(1))
        first = reset_for_retrain(task)
        after = Row(task).r
        z = np.load(OUT / "arrays" / f"{safe(task)}.npz", allow_pickle=True)
        ok = (first and set(after["status"]) == set(kept_steps) and "done" not in after and "behaviour" not in after
              and "gluing" not in after and after["dim_g"] == 6 and after["depths"] == {"at": 3}
              and after["C_mean"] == [1.0] and after["toric_summary"] == {"q": 3}
              and set(z.files) == {"markov", "C", "purity_states"} and after.get(RETRAIN_FLAG))
        r2 = Row(task)
        r2.r["status"]["behaviour"] = "ok"
        r2.save()
        second = reset_for_retrain(task)
        ok = ok and not second and Row(task).r["status"].get("behaviour") == "ok"
        add("retrain: clears training and presheaf with their arrays, keeps the 9 other steps and dim g, once", ok)
    OUT = saved_out
    cov = covariance_tasks()
    add("redo: covariance_tasks lists the COVARIANCE problems in run order", len(cov) > 0 and cov == sorted(
        cov, key=lambda t: tasks().index(t)), f"{len(cov)} problems")

    n = 6
    tfim = [("".join("Z" if q in (i, (i + 1) % n) else "I" for q in range(n))) for i in range(n)] + \
           ["".join("X" if q == i else "I" for q in range(n)) for i in range(n)]
    add("free fermions: periodic TFIM terms give a line graph", frustration_is_line_graph(tfim))
    heis = [("".join(a if q in (i, i + 1) else "I" for q in range(n))) for i in range(n - 1) for a in "XYZ"]
    add("free fermions: Heisenberg chain terms do not", not frustration_is_line_graph(heis))
    xy = [("".join(a if q in (i, i + 1) else "I" for q in range(n))) for i in range(n - 1) for a in "XY"]
    add("free fermions: XY chain terms (XX + YY, open) give a line graph", frustration_is_line_graph(xy))

    import expA_circuits as E
    d = P.load_problem("spin-generator-2:TFIM-periodic:n=4:h:far")
    tr, te = np.flatnonzero(d["split"] == "TRAIN"), np.flatnonzero(d["split"] == "TEST")
    full = E.FullSpace(4)
    old = E.train(full.embed(d["states"][tr]), d["y"][tr].astype(float), full.embed(d["states"][te]),
                  d["y"][te].astype(float), 2, "fixed", full, np.random.default_rng(5))
    circ = P.Circuit(P.generators(d), 4)
    # expA draws the angles (L, 2) as (theta_ZZ, phi_X), the same order as pipeline's generators (ZZ then X)
    new = train(circ, P.encode(d, tr), d["y"][tr].astype(float), P.encode(d, te), d["y"][te].astype(float), 2,
                np.full(2, 0.5), np.random.default_rng(5))
    add("training = expA_circuits.train (periodic TFIM n=4, fixed observable, same seed)",
        abs(old["curve"][-1] - new["final_loss"]) < 1e-9 and abs(old["test_acc"] - new["test_acc"]) < 1e-12,
        f"{old['curve'][-1]:.12f} vs {new['final_loss']:.12f}")

    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(160, 3))
    y = np.sin(X[:, 0]) + X[:, 1]
    kr = kernel_ridge(X[:120], y[:120], X[120:], y[120:])
    add("kernel ridge recovers sin(x1) + x2 (test MSE < 0.05)", kr["test_mse"] < 0.05, kr)
    p_tr, p_te = [d["paulis"][i] for i in tr], [d["paulis"][i] for i in te]
    yt, ye = d["y"][tr].astype(float), d["y"][te].astype(float)
    lw = lewis_learner(p_tr, yt, p_te, ye, 4, "periodic")
    Xc, _ = coefficient_matrix(p_tr + p_te)
    kq = kernel_ridge(Xc[:len(tr)], yt, Xc[len(tr):], ye)
    add("Lewis et al. learner and kernel ridge read TFIM's phase from h (test accuracy >= 0.9)",
        lw.get("test_acc", 0) >= 0.9 and kq.get("test_acc", 0) >= 0.9, {"lewis": lw, "krr": kq})
    print(f"dataset_run checks: {sum(r['pass'] for r in res)} / {len(res)} pass")
    rng_z = np.random.default_rng(3)                     # 23 Nov: sparse Zhou Laplacian = dense one
    worst = 0.0
    for _ in range(20):
        n0 = int(rng_z.integers(4, 25))
        cs = [{"vertices": tuple(sorted(rng_z.choice(n0, size=int(rng_z.integers(1, 4)), replace=False).tolist()))}
              for _ in range(int(rng_z.integers(n0, 60)))] + [{"vertices": tuple(range(n0))}]
        w = rng_z.uniform(0.2, 3.0, len(cs))
        worst = max(worst, float(np.abs(P.zhou_laplacian(n0, cs, w) - P.zhou_laplacian_sparse(n0, cs, w)).max()))
    add("sparse Zhou Laplacian = dense one (20 random weighted hypergraphs)", worst < 1e-12, f"max difference {worst:.1e}")
    return res


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "checks":
        checks()
    elif cmd == "one":
        run_one(sys.argv[2])
    elif cmd == "run":
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, K = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(K))
        todo = [t for j, t in enumerate(tasks()) if j % shard[1] == shard[0]]
        log(f"=== run shard {shard[0]}/{shard[1]}: {len(todo)} problems")
        for t in todo:
            try:
                run_one(t)
            except Exception:
                log(f"{t}: FAILED {traceback.format_exc(limit=5)}")
    elif cmd == "retrain":                                       # 11 Dec: phase I with 5 restarts
        lst = sys.argv[sys.argv.index("--list") + 1]
        allt = [t for t in Path(lst).read_text().splitlines() if t.strip()]
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, K = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(K))
        todo = [t for j, t in enumerate(allt) if j % shard[1] == shard[0]]
        log(f"=== retrain shard {shard[0]}/{shard[1]} of {lst}: {len(todo)} problems, {RESTARTS} restarts")
        for t in todo:
            try:
                reset_for_retrain(t)
                run_one(t)
            except Exception:
                log(f"{t}: FAILED {traceback.format_exc(limit=5)}")
    elif cmd == "phi":                                           # 11 Dec: the Φ step on rows already done
        allt = tasks()
        if "--list" in sys.argv:
            allt = [t for t in Path(sys.argv[sys.argv.index("--list") + 1]).read_text().splitlines() if t.strip()]
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, K = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(K))
        todo = [t for j, t in enumerate(allt) if j % shard[1] == shard[0]]
        log(f"=== phi shard {shard[0]}/{shard[1]}: {len(todo)} problems")
        for t in todo:
            try:
                row = Row(t)
                st_ = row.r["status"]
                others = [v for k_, v in st_.items() if k_ != "phi"]
                # only rows of this machine whose every other step is ok (a missing file, a row another worker is
                # still computing or a deferred step is skipped, so this command never starts a problem from scratch)
                if not row.path.exists() or st_.get("phi") == "ok" or not others or any(v != "ok" for v in others):
                    continue
                tot = row.r.get("total_seconds")
                row.r["done"] = False                            # run_one skips done rows; every other step stays ok
                row.save()
                run_one(t)
                row = Row(t)                                     # run_one rewrites total_seconds with this run's time;
                row.r["total_seconds"] = tot                     # the original is put back (Φ's own time is in seconds)
                row.save()
            except Exception:
                log(f"{t}: FAILED {traceback.format_exc(limit=5)}")
    elif cmd == "redo-covariance":                               # 24 Nov: new COVARIANCE circuits
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, K = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(K))
        todo = [t for j, t in enumerate(covariance_tasks()) if j % shard[1] == shard[0]]
        log(f"=== redo-covariance shard {shard[0]}/{shard[1]}: {len(todo)} problems")
        for t in todo:
            try:
                reset_for_redo(t)
                run_one(t)
            except Exception:
                log(f"{t}: FAILED {traceback.format_exc(limit=5)}")
    elif cmd in ("audit-vp", "audit-run"):                       # 18 Dec 2026 (audit)
        # audit-vp: rows already done (DIAGONAL, GRAPH, QUANTUM): the classical learners again (scaler inside the
        #   folds), then behaviour_vp and phi_vp; every other step is kept. Needs DALAS_VP=1 (set here).
        # audit-run: problems run from scratch (COVARIANCE with its rescaled coefficients), DALAS_AUDIT=1 required.
        lst = sys.argv[sys.argv.index("--list") + 1]
        allt = [t for t in Path(lst).read_text().splitlines() if t.strip()]
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, K = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(K))
        todo = [t for j, t in enumerate(allt) if j % shard[1] == shard[0]]
        if cmd == "audit-run" and not AUDIT:
            sys.exit("audit-run needs DALAS_AUDIT=1")
        os.environ["DALAS_VP"] = "1"
        log(f"=== {cmd} shard {shard[0]}/{shard[1]} of {lst}: {len(todo)} problems")
        for t in todo:
            try:
                if cmd == "audit-vp":
                    row = Row(t)
                    if not row.path.exists() or row.r.get("audit_vp_18dec") == "done":
                        continue
                    if not row.r.get("audit_vp_18dec"):
                        row.r["classical_krr_before_18dec"] = row.r.get("classical_krr")
                        for st_ in ("classical", "behaviour_vp", "phi_vp"):
                            row.r["status"].pop(st_, None)
                        row.r["audit_vp_18dec"] = "started"
                    row.r["done"] = False
                    row.save()
                    tot = row.r.get("total_seconds")
                    run_one(t)
                    row = Row(t)
                    row.r["total_seconds"] = tot
                    if all(row.r["status"].get(s_) == "ok" for s_ in ("classical", "behaviour_vp", "phi_vp")):
                        row.r["audit_vp_18dec"] = "done"
                    row.save()
                else:
                    run_one(t)
            except Exception:
                log(f"{t}: FAILED {traceback.format_exc(limit=5)}")
    elif cmd == "budget":
        budget()
    elif cmd == "large":                                     # the problems that need a large-memory node
        import sqlite3
        db = sqlite3.connect(P.DATA / "harvest.sqlite")
        rows = db.execute("SELECT task_id, n_train FROM task WHERE n_train > ? ORDER BY n_train DESC", (CECH_MAX,)).fetchall()
        for t, nt in rows:
            gb = 8 * nt ** 3 / 6 / 1e9
            where = "large-memory node" if gb > JOB_MEM_GB else "ordinary job"
            print(f"{nt:5d} training inputs, about {gb:.1f} GB of triangle values ({where})  {t}")
    elif cmd == "assemble":
        assemble()


if __name__ == "__main__":
    main()
