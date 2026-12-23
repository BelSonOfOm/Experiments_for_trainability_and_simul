"""sfreq.py — S_freq, the spread of the Fourier-coefficient variances over the frequencies (READINGS_LOCKED.md, 23 Nov 2026;
law: LAWS.md §6). Encoded types (COVARIANCE, GRAPH, DIAGONAL) where dim g finished; not QUANTUM.

WHAT, per problem:
  1. g: the Lie closure of the circuit's generators (fast_lie.lie_basis, its dimension checked against the stored dim g).
  2. Its splitting into a center and simple pieces g_1..g_k (LAWS.md §6). The center is the kernel of sum_g ad_g^T ad_g.
     On the rest, S = ad_x ad_y + ad_y ad_x for two random x, y in g is symmetric and maps every simple piece into itself
     (each piece is an ideal), so its eigenvectors can be chosen inside the pieces; eigenvectors of one eigenvalue are
     grouped, and two groups belong to the same piece when some generator's ad couples them. A piece is irreducible under
     ad, so its groups are connected, and groups of different pieces are never coupled: the connected components are the
     pieces. This relies on no eigenvalue of S being shared by two pieces, which random x, y make unlikely; it is checked
     by redoing the splitting with another pair x, y (seed 1) and requiring the same pieces, and by requiring every
     piece to be mapped into itself by every generator.
  3. The frequencies: S(x) = exp(-i gamma sum_t x_t P_t) over the Z strings P_t of the training inputs' M(x) (identity
     left out), m_t(z) = ±1 the eigenvalue of P_t on basis state z, Omega = all differences m(z) - m(z'), and
     rho_w = (1/d) sum over pairs (z, z') with m(z) - m(z') = w of |z><z'| (LAWS.md §6).
  4. V_w = sum_j P_j(O) P_j(rho_w) / dim g_j, with P_j(X) = sum |Tr(B_b X)|^2 over a Hilbert-Schmidt orthonormal basis B_b
     of g_j, and O = pipeline.observable_pauli(generators, ones), the generator sum with unit weights (S_freq does not
     change when O is multiplied by a constant).
  5. S_freq = (sum_{w != 0} V_w)^2 / (|Omega \ {0}| sum_{w != 0} V_w^2).
  Also written: S_freq_data, the same with V_w multiplied by |a_w|^2, a_w = (1/N) sum_i exp(-i gamma x_i . w), the weight of
  rho_w in the mean training state (1/N) sum_i rho(x_i) (READINGS_LOCKED.md's wording); which of the two is the locked
  reading is Charbel's to say.
Usage (from LAYER0/code):  python3 sfreq.py checks      known answers
                           python3 sfreq.py run K J     part J of K (resumable), one JSON line per problem in results/sfreq/
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ["DALAS_EDA_PHASE1"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eda_phase1 as E   # noqa: E402
import fast_lie          # noqa: E402
import pipeline as P     # noqa: E402

OUT = (Path(os.environ["DALAS_READINGS_ROOT"]) / "readings" / "sfreq") if os.environ.get("DALAS_READINGS_ROOT") \
    else HERE.parent / "results" / "sfreq"     # 12 Dec: phase II on a PPTI machine
ENCODED = ("COVARIANCE", "GRAPH", "DIAGONAL")


def to_pauli_c(Ms: np.ndarray, n: int) -> np.ndarray:
    """fast_lie.to_pauli without taking the real part: c[j, a] = Tr(P_a M_j) / 2^n for any (not only Hermitian) M_j."""
    D = Ms.shape[0]
    T = Ms.reshape((D,) + (2,) * (2 * n))
    for k in range(n):
        T = np.tensordot(T, fast_lie.SIG, axes=([1, 1 + (n - k)], [2, 1]))
    return T.reshape(D, 4 ** n) / 2 ** n


def basis_matrix(basis: list, n: int) -> np.ndarray:
    """C (dim g x 4^n): row b = Pauli coordinates of the orthonormal basis element M_b (Tr(M_a M_b) / 2^n = delta_ab)."""
    C = np.zeros((len(basis), 4 ** n))
    for b, e in enumerate(basis):
        for key, x in e.items():
            C[b, np.ravel_multi_index(key, (4,) * n)] = x
    return C


def ad_matrix(X: np.ndarray, Ms: np.ndarray, C: np.ndarray, n: int) -> np.ndarray:
    """ad_X on g in the basis M_b: column b = coordinates of i[X, M_b] (antisymmetric for Hermitian X in g)."""
    comm = 1j * (X @ Ms - Ms @ X)
    return C @ fast_lie.to_pauli(comm, n).T


def split(C: np.ndarray, Ms: np.ndarray, G: list, n: int, seed: int) -> tuple:
    """center (D x c) and the simple pieces [Q_j (D x dim_j)], orthonormal columns in the coordinates of g."""
    D = C.shape[0]
    ads = [ad_matrix(g, Ms, C, n) for g in G]
    N = sum(a.T @ a for a in ads)
    w, V = np.linalg.eigh(N)
    tol = 1e-10 * max(1.0, float(w.max()))
    Zc, W = V[:, w < tol], V[:, w >= tol]
    rng = np.random.default_rng(seed)
    x, y = (np.tensordot(rng.normal(size=D), Ms, axes=1) for _ in range(2))
    ax, ay = ad_matrix(x, Ms, C, n), ad_matrix(y, Ms, C, n)
    S = W.T @ (ax @ ay + ay @ ax) @ W
    ev, U = np.linalg.eigh((S + S.T) / 2)
    Vs = W @ U
    gap = 1e-7 * max(1.0, float(np.abs(ev).max()))
    lab = np.concatenate([[0], np.cumsum(np.diff(ev) > gap)])          # eigenvalue groups (ev sorted)
    ng = int(lab[-1]) + 1
    parent = list(range(ng))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a in ads:
        B = Vs.T @ a @ Vs
        cpl = np.bincount((lab[:, None] * ng + lab[None, :]).ravel(), weights=(B * B).ravel(), minlength=ng * ng).reshape(ng, ng)
        for i, j in zip(*np.nonzero(cpl > 1e-12 * max(1e-300, float(cpl.max())))):
            ri, rj = root(int(i)), root(int(j))
            if ri != rj:
                parent[ri] = rj
    comp = np.array([root(int(g)) for g in lab])
    pieces = [Vs[:, comp == r] for r in sorted(set(comp.tolist()))]
    worst = max((float(np.linalg.norm(a @ Q - Q @ (Q.T @ a @ Q))) for a in ads for Q in pieces), default=0.0)
    return Zc, pieces, worst


def same_pieces(A: list, B: list) -> bool:
    if sorted(q.shape[1] for q in A) != sorted(q.shape[1] for q in B):
        return False
    PB = [q @ q.T for q in B]
    return all(min(float(np.abs(q @ q.T - pb).max()) for pb in PB) < 1e-6 for q in A)


def frequencies(m: np.ndarray) -> tuple:
    """Omega as rows (all differences m(z) - m(z')), and a dict row bytes -> index."""
    d = m.shape[0]
    diff = (m[:, None, :] - m[None, :, :]).reshape(d * d, -1).astype(np.int8)
    Om = np.unique(diff, axis=0)
    return Om, {r.tobytes(): i for i, r in enumerate(Om)}


def rho_coords(C: np.ndarray, m: np.ndarray, n: int, index: dict, nOm: int) -> np.ndarray:
    """(|Omega| x D) complex: Tr(B_b rho_w) for the HS-orthonormal B_b = M_b / sqrt(2^n), from the Pauli strings of g:
    <z'|P|z> is nonzero only for z' = z xor a (a = X part of P), with value i^{#Y} (-1)^{z . (Y or Z part)}."""
    d = 2 ** n
    sup = np.flatnonzero(np.abs(C).max(0) > 1e-13)
    codes = np.array(np.unravel_index(sup, (4,) * n)).T                  # (L, n), qubit 0 first
    zb = (np.arange(d)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1    # (d, n)
    amask = ((codes == 1) | (codes == 2)).astype(int)
    zmask = ((codes == 2) | (codes == 3)).astype(int)
    nY = (codes == 2).sum(1)
    pw = 1 << (n - 1 - np.arange(n))
    Rs, Cs, Vs = [], [], []
    for L0 in range(0, len(sup), 512):
        sl = slice(L0, L0 + 512)
        a_int = amask[sl] @ pw
        phase = (1j ** nY[sl])[:, None] * (-1.0) ** (zmask[sl] @ zb.T)   # (l, d)
        zt = np.arange(d)[None, :] ^ a_int[:, None]                         # z' = z xor a
        w = (m[None, :, :] - m[zt]).astype(np.int8)                         # (l, d, T): m(z) - m(z')
        rows = np.array([index[r.tobytes()] for r in w.reshape(-1, w.shape[-1])]).reshape(w.shape[:2])
        cols = np.broadcast_to(np.arange(L0, L0 + phase.shape[0])[:, None], rows.shape)
        Rs.append(rows.ravel()); Cs.append(cols.ravel()); Vs.append(phase.ravel() / d)
    from scipy.sparse import coo_matrix
    F = coo_matrix((np.concatenate(Vs), (np.concatenate(Rs), np.concatenate(Cs))), shape=(nOm, len(sup))).tocsr()   # duplicates summed
    return np.asarray(F @ C[:, sup].T) / math.sqrt(d)        # Tr(B_b rho) = sum_P C_bP Tr(P rho) / sqrt(2^n), B_b = M_b / sqrt(2^n)


def law(C, Zc, pieces, G_pauli: dict, m: np.ndarray, n: int, X: np.ndarray | None) -> dict:
    d = 2 ** n
    Om, index = frequencies(m)
    R = rho_coords(C, m, n, index, len(Om))
    o = np.zeros(4 ** n)
    for s, c in G_pauli.items():
        o[np.ravel_multi_index(P.to_codes(s), (4,) * n)] = c
    oc = math.sqrt(d) * (C @ o)
    PO = np.array([float(np.sum((Q.T @ oc) ** 2)) for Q in pieces])
    PR = np.stack([np.sum(np.abs(R @ Q) ** 2, axis=1) for Q in pieces], axis=1) if pieces else np.zeros((len(Om), 0))
    dims = np.array([Q.shape[1] for Q in pieces], float)
    V = PR @ (PO / dims) if pieces else np.zeros(len(Om))
    nz = np.any(Om != 0, axis=1)
    out = {"n_frequencies": int(nz.sum()), "pieces": sorted(int(x) for x in dims), "center": int(Zc.shape[1]),
           "V_sum": float(V[nz].sum()), "S_freq": spread(V[nz])}
    if X is not None:
        a = np.exp(-1j * P.GAMMA * (X @ Om.T.astype(float))).mean(0)       # weight of rho_w in the mean training state
        out["S_freq_data"] = spread((np.abs(a) ** 2 * V)[nz])
    return {"Om": Om, "V": V, "out": out}


def su_blocks(gens: list, n: int, dim_g: int):
    """The two parity sectors V+, V- of X^{(x)n} when g = su(V+) + su(V-) (26 Nov). If every generator commutes with the
    parity X^{(x)n}, g is block diagonal on V+ and V- (dimension 2^(n-1) each), so g lies in u(V+) + u(V-). If moreover
    dim g = 2 (4^(n-1) - 1) = dim su(V+) + dim su(V-), then g = su(V+) + su(V-): a compact g splits into its semisimple part
    and its center, and any semisimple subalgebra of su(V+) + su(V-) other than the whole has dimension at most
    dim su(2^(n-1)) + dim su(2^(n-1) - 1) (a maximal subalgebra of su(N) has dimension at most (N-1)^2 - 1 + 1), which with
    a center of dimension at most 2 stays below 2 (4^(n-1) - 1) for n >= 3. Returns the projectors, or None."""
    d = 2 ** n
    if dim_g != 2 * ((d // 2) ** 2 - 1):
        return None
    Pm = fast_lie.mat({"X" * n: 1.0}, n)
    if any(float(np.abs(fast_lie.mat(g, n) @ Pm - Pm @ fast_lie.mat(g, n)).max()) > 1e-12 for _, g in gens):
        return None
    return [(np.eye(d) + Pm) / 2, (np.eye(d) - Pm) / 2]


def law_blocks(Pis: list, O: np.ndarray, m: np.ndarray, n: int, X: np.ndarray | None) -> dict:
    """LAWS.md §6 with g = sum_j su(V_j): P_j(Y) = ||Pi_j Y Pi_j||^2 - |Tr(Pi_j Y)|^2 / dim V_j (the part of Y in su(V_j),
    complexified for a non-Hermitian Y; for one block this is §6's su(2^n) closed form), dim g_j = (dim V_j)^2 - 1."""
    d = 2 ** n
    Om, index = frequencies(m)
    W = np.array([[index[(m[z] - m[zp]).astype(np.int8).tobytes()] for zp in range(d)] for z in range(d)])
    PR, PO, dims = [], [], []
    for Pi in Pis:
        k = float(np.trace(Pi).real)
        A = Pi @ O @ Pi
        PO.append(float(np.sum(np.abs(A) ** 2) - abs(np.trace(Pi @ O)) ** 2 / k))
        pr = np.zeros(len(Om))
        tr = np.zeros(len(Om), complex)
        for c0 in range(0, len(Om), 512):
            ids = np.arange(c0, min(c0 + 512, len(Om)))
            R = (W[None, :, :] == ids[:, None, None]).astype(float) / d        # rho_w for these w
            B = Pi @ R @ Pi                                                 # batched over w
            pr[ids] = np.sum(np.abs(B) ** 2, axis=(1, 2))
            tr[ids] = np.einsum("wij,ji->w", R, Pi)
        PR.append(pr - np.abs(tr) ** 2 / k)
        dims.append(k * k - 1)
    V = np.stack(PR, axis=1) @ (np.array(PO) / np.array(dims))
    nz = np.any(Om != 0, axis=1)
    out = {"n_frequencies": int(nz.sum()), "pieces": sorted(int(x) for x in dims), "center": 0,
           "V_sum": float(V[nz].sum()), "S_freq": spread(V[nz]), "method": "su blocks (parity sectors)"}
    if X is not None:
        a = np.exp(-1j * P.GAMMA * (X @ Om.T.astype(float))).mean(0)
        out["S_freq_data"] = spread((np.abs(a) ** 2 * V)[nz])
    return {"Om": Om, "V": V, "out": out}


def spread(V: np.ndarray):
    q = float(np.sum(V ** 2))
    return float(np.sum(V) ** 2 / (len(V) * q)) if q > 0 and len(V) else None


def encoding(d: dict, tr: np.ndarray) -> tuple:
    """Z strings of the training inputs (identity left out), m (d x T) and the coefficient matrix X (N x T)."""
    n = d["n"]
    strings = sorted({s for i in tr for s in d["paulis"][i] if set(s) - {"I"}})
    if any(set(s) - {"I", "Z"} for s in strings):
        raise ValueError("encoding string not diagonal")
    zb = (np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    sup = np.array([[ch == "Z" for ch in s] for s in strings], int)
    m = (1 - 2 * ((zb @ sup.T) % 2)).astype(np.int8)
    X = np.array([[d["paulis"][i].get(s, 0.0) for s in strings] for i in tr])
    return strings, m, X


def one(task: str) -> dict:
    r = json.loads(E.find("rows", f"{E.fname(task)}.json").read_text())
    o = {"task": task, "type": r["type"], "n": r["n"]}
    if r["type"] not in ENCODED or not r["dim_g_finished"]:
        return o | {"skipped": "not encoded or g unfinished"}
    d = P.load_problem(task)
    n = d["n"]
    tr = np.flatnonzero(d["split"] == "TRAIN")
    gens = P.generators(d)
    t0 = time.time()
    Pis = su_blocks(gens, n, r["dim_g"])
    if Pis is not None:
        _, m, X = encoding(d, tr)
        O = fast_lie.mat(P.observable_pauli(gens, np.ones(len(gens))), n)
        res = law_blocks(Pis, O, m, n, X)
        return o | res["out"] | {"dim_g": r["dim_g"], "n_strings": int(m.shape[1]), "sec": round(time.time() - t0, 1)}
    if r["dim_g"] > 600 and os.environ.get("DALAS_LARGE_NODE") != "1":
        return o | {"error": "deferred: dim g > 600 without the closed form, run with DALAS_LARGE_NODE=1"}
    lb = fast_lie.lie_basis(gens, n, max_dim=r["dim_g"])
    if lb["dim"] != r["dim_g"]:
        raise RuntimeError(f"dim g {lb['dim']} != stored {r['dim_g']}")
    C = basis_matrix(lb["basis"], n)
    Ms = np.array([fast_lie.from_pauli(c, n) for c in C])
    G = [fast_lie.mat(g, n) for _, g in gens]
    Zc, pieces, inv = split(C, Ms, G, n, seed=0)
    _, pieces1, _ = split(C, Ms, G, n, seed=1)
    _, m, X = encoding(d, tr)
    res = law(C, Zc, pieces, P.observable_pauli(gens, np.ones(len(gens))), m, n, X)
    o.update(res["out"])
    o.update({"dim_g": r["dim_g"], "ideal_check": inv, "same_pieces_seed1": same_pieces(pieces, pieces1),
              "n_strings": int(m.shape[1]), "sec": round(time.time() - t0, 1)})
    return o


def run(K: int, J: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = set()
    for f in OUT.glob("sf_*.jsonl"):
        for l in f.open():
            if l.strip():
                q = json.loads(l)
                if "error" not in q:
                    have.add(q["task"])
    with (OUT / f"sf_{J}of{K}.jsonl").open("a") as f:
        for t in [t for i, t in enumerate(E.done_tasks()) if i % K == J and t not in have]:   # 13 Dec: stable split (roughness_null.py)
            try:
                q = one(t)
            except Exception as e:  # noqa: BLE001
                q = {"task": t, "error": repr(e)[:300]}
            f.write(json.dumps(q) + "\n")
            f.flush()


def checks() -> bool:
    """Known answers from code/check_lie_fourier.py (23 Nov): its exact splitting (commutant of the adjoint action) and
    its V_w (pred_var), on its four families; the su(4) closed form of LAWS.md §6; rho_w against the encoded states."""
    import functools
    import itertools
    src = (HERE / "check_lie_fourier.py").read_text().split("def check(")[0]
    ref: dict = {}
    exec(src, ref)                                         # its pauli, lie_basis, decompose; no checks run
    ok = True
    fams = [(2, ['XI', 'IX', 'ZZ', 'YI', 'IY'], ['ZZ', 'ZI'], [1, .5, .3, 0, 0]),
            (4, ['ZZII', 'IZZI', 'IIZZ', 'ZIIZ', 'XIII', 'IXII', 'IIXI', 'IIIX'], ['ZZII', 'IZZI', 'IIZZ', 'ZIIZ', 'ZIII'], [1, 1, 1, 1, .7, .7, .7, .7]),
            (4, ['XIII', 'ZIII', 'IXII', 'IZZI', 'IIXI', 'IIIZ'], ['ZZII', 'IZZI', 'ZIII', 'IIIZ'], [1, .4, .8, .6, 1, .5]),
            (3, ['XII', 'IXI', 'IIX', 'ZZI', 'IZZ'], ['ZZI', 'IZZ', 'ZII'], [1.5, 0.1, 0.9, 1.2, 0.05])]
    for n, gs, es, wts in fams:
        d = 2 ** n
        gens = [(s, {s: 1.0}) for s in gs]
        lb = fast_lie.lie_basis(gens, n)
        C = basis_matrix(lb["basis"], n)
        Ms = np.array([fast_lie.from_pauli(c, n) for c in C])
        G = [fast_lie.mat({s: 1.0}, n) for s in gs]
        Zc, pieces, inv = split(C, Ms, G, n, seed=0)
        _, pieces1, _ = split(C, Ms, G, n, seed=1)
        zb = (np.arange(d)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
        sup = np.array([[ch == "Z" for ch in s] for s in es], int)
        m = (1 - 2 * ((zb @ sup.T) % 2)).astype(np.int8)
        res = law(C, Zc, pieces, {s: w for s, w in zip(gs, wts)}, m, n, None)
        # reference: check_lie_fourier's own construction
        GR = [ref["pauli"](s) for s in gs]
        B = ref["lie_basis"](GR)
        cen, comps = ref["decompose"](B, GR)
        O = sum(w * g for w, g in zip(wts, GR))
        coords = lambda Xm: np.array([np.trace(b @ Xm) for b in B])
        keys = {}
        for z in range(d):
            for zp in range(d):
                keys.setdefault(tuple((m[z] - m[zp]).astype(int)), []).append((z, zp))
        oc = coords(O).real
        refV = {}
        for k, pairs in keys.items():
            Rm = np.zeros((d, d), complex)
            for z, zp in pairs:
                Rm[z, zp] = 1 / d
            rc = coords(Rm)
            refV[k] = sum(np.sum(np.abs(Cj.T @ oc) ** 2) * np.sum(np.abs(Cj.T @ rc) ** 2) / Cj.shape[1] for Cj in comps)
        mine = {tuple(int(t) for t in w): v for w, v in zip(res["Om"], res["V"])}
        dv = max(abs(mine[k] - refV[k]) for k in refV)
        good = (sorted(c.shape[1] for c in comps) == res["out"]["pieces"] and (cen.shape[1] if cen.size else 0) == res["out"]["center"]
                and set(mine) == set(refV) and dv < 1e-10 and inv < 1e-8 and same_pieces(pieces, pieces1))
        ok &= good
        print(f"n={n} {gs[:3]}...: pieces {res['out']['pieces']} center {res['out']['center']} vs reference "
              f"{sorted(c.shape[1] for c in comps)} {cen.shape[1] if cen.size else 0}; {len(refV)} frequencies; "
              f"max |V - reference| {dv:.1e}; ideals {inv:.1e}", "ok" if good else "FAIL")
    # su(4) closed form (LAWS.md §6): V_w = (|O|^2 - (Tr O)^2/d)(|R(w)|/d^2 - delta_w0/d)/(d^2 - 1) with |O|^2 = Tr O^2
    n, gs, es, wts = fams[0]
    d = 4
    gens = [(s, {s: 1.0}) for s in gs]
    lb = fast_lie.lie_basis(gens, n)
    C = basis_matrix(lb["basis"], n)
    Ms = np.array([fast_lie.from_pauli(c, n) for c in C])
    Zc, pieces, _ = split(C, Ms, [fast_lie.mat({s: 1.0}, n) for s in gs], n, seed=0)
    zb = (np.arange(d)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    m = (1 - 2 * ((zb @ np.array([[ch == "Z" for ch in s] for s in es], int).T) % 2)).astype(np.int8)
    res = law(C, Zc, pieces, dict(zip(gs, wts)), m, n, None)
    O = sum(w * ref["pauli"](s) for s, w in zip(gs, wts))
    cnt = {}
    for z in range(d):
        for zp in range(d):
            cnt[tuple((m[z] - m[zp]).astype(int))] = cnt.get(tuple((m[z] - m[zp]).astype(int)), 0) + 1
    worst = 0.0
    for w, v in zip(res["Om"], res["V"]):
        k = tuple(int(t) for t in w)
        cf = (np.trace(O @ O).real - np.trace(O).real ** 2 / d) * (cnt[k] / d ** 2 - (1.0 / d if not any(k) else 0)) / (d ** 2 - 1)
        worst = max(worst, abs(cf - v))
    good = res["out"]["pieces"] == [15] and worst < 1e-12
    ok &= good
    print(f"su(4) closed form: pieces {res['out']['pieces']}, max difference {worst:.1e}", "ok" if good else "FAIL")
    # rho_w on a real problem: sum_w exp(-i gamma x.w) rho_w = rho(x) from pipeline.encode
    t = [x for x in E.done_tasks() if x.startswith("MOABB:BNCI2014_001:n=4")][0]
    dd = P.load_problem(t)
    tr = np.flatnonzero(dd["split"] == "TRAIN")
    strings, m, X = encoding(dd, tr)
    Om, index = frequencies(m)
    n, dim = dd["n"], 2 ** dd["n"]
    rho_w = np.zeros((len(Om), dim, dim), complex)
    for z in range(dim):
        for zp in range(dim):
            rho_w[index[(m[z] - m[zp]).astype(np.int8).tobytes()], z, zp] += 1 / dim
    psi = P.encode(dd, tr[:3])
    worst = 0.0
    for i in range(3):
        rec = np.tensordot(np.exp(-1j * P.GAMMA * (Om.astype(float) @ X[i])), rho_w, axes=1)
        worst = max(worst, float(np.abs(rec - np.outer(psi[:, i], psi[:, i].conj())).max()))
    lb = fast_lie.lie_basis(P.generators(dd), n)
    C = basis_matrix(lb["basis"], n)
    Rmine = rho_coords(C, m, n, index, len(Om))
    Rref = math.sqrt(dim) * (to_pauli_c(rho_w, n) @ C.T)
    dr = float(np.abs(Rmine - Rref).max())
    good = worst < 1e-12 and dr < 1e-12
    ok &= good
    print(f"{t}: Fourier sum vs encoded states {worst:.1e}; rho_w coordinates, fast route vs explicit matrices {dr:.1e}",
          "ok" if good else "FAIL")
    worst, nb = 0.0, 0                                   # closed form (su blocks) against the full route
    for t in [x for x in E.done_tasks() if x.startswith(("MOABB:", "TS-archive:")) and ":n=4:" in x][::8][:10]:
        dd = P.load_problem(t)
        tr = np.flatnonzero(dd["split"] == "TRAIN")
        gens = P.generators(dd)
        r = json.loads(E.find("rows", f"{E.fname(t)}.json").read_text())
        Pis = su_blocks(gens, dd["n"], r["dim_g"])
        if Pis is None:
            continue
        nb += 1
        _, m, X = encoding(dd, tr)
        Op = P.observable_pauli(gens, np.ones(len(gens)))
        rb = law_blocks(Pis, fast_lie.mat(Op, dd["n"]), m, dd["n"], X)
        lb = fast_lie.lie_basis(gens, dd["n"])
        C = basis_matrix(lb["basis"], dd["n"])
        Ms = np.array([fast_lie.from_pauli(c, dd["n"]) for c in C])
        Zc, pieces, _ = split(C, Ms, [fast_lie.mat(g, dd["n"]) for _, g in gens], dd["n"], seed=0)
        rf = law(C, Zc, pieces, Op, m, dd["n"], X)
        worst = max(worst, float(np.abs(rb["V"] - rf["V"]).max() / np.abs(rf["V"]).max()),
                    abs(rb["out"]["S_freq"] - rf["out"]["S_freq"]), abs(rb["out"]["S_freq_data"] - rf["out"]["S_freq_data"]))
        worst = max(worst, 0.0 if rb["out"]["pieces"] == rf["out"]["pieces"] else 1.0)
    good = nb >= 5 and worst < 1e-10
    ok &= good
    print(f"closed form (su blocks) vs full route on {nb} COVARIANCE n = 4 problems: largest difference {worst:.1e}",
          "ok" if good else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    if sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    run(int(sys.argv[2]), int(sys.argv[3]))
