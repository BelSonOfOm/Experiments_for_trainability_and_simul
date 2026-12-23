"""toric_patterns_check.py — independent check of the toric readings of layer 0 (two-connection degrees), Claude, 28 Nov 2026.

WHAT THIS FILE CHECKS, against what toric_complete.py stored for the 159 problems scanned completely:
  A. P = m(m+1)/2, the number of pairs of connections (a connection may pair with itself).
  B. Q_ee, the quadratic relations edge.edge, by matrix algebra on the adjacency matrix A of layer 0:
       Q_ee = #C4 - #K4  (subgraph counts, not induced).
     Reason (Claude's derivation, for Charbel to check): an edge+edge multidegree b with four distinct inputs splits in
     k_b = number of perfect matchings of those four inputs present in layer 0, k_b in {1,2,3}; the other edge+edge
     multidegrees (2u+2v and 2u+v+w) split once. For k in {1,2,3}, k - 1 = C(k,2) - C(k,3); two distinct perfect matchings
     of four vertices form exactly one 4-cycle, three form a K4.
     #C4 = (tr A^4 - 2 sum_v d_v^2 + sum_v d_v) / 8   (closed walks of length 4; Alon, Yuster & Zwick 1997, Sec. 6)
     #K4 = hom(K4, A) / 24, a tensor-network contraction (einsum).
  C. Q and F by type, from the fibre table built by hashing every pair (a different route from toric_complete.py's
     lexicographic rule).
  D. The Betti sums WITHOUT homology. By Miller & Sturmfels Thm 9.2, beta_{i,b} = dim H~_{i-1}(K^b). By facts (a)-(c) of
     toric_complete.py, K^b is k_b disjoint simplices (the two-connection factorisations) plus, for 6-slot b only, the
     complex Y_b whose facets are the supports of the three-edge factorisations of b, disjoint from them. Hence
       sum_i (-1)^i beta_{i,b} = -chi~(K^b) = -(k_b - 1 + chi(Y_b))      (Euler-Poincare formula, Hatcher Thm 2.44)
       beta_{1,b} = (number of connected components of K^b) - 1 = k_b + c(Y_b) - 1.
     So  -S1 + S2 - S3 = -Q - sum_b chi(Y_b)  and  S1 = Q + sum_b c(Y_b), with chi(Y_b) and c(Y_b) read from a lookup table
     indexed by which three-edge factorisations of b are present. Only counting, no rank computation.
Run:  python3 toric_patterns_check.py DATA_DIR OUT_CSV
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np


# ================================================================ templates for the three-edge factorisations
def three_edge_templates(mult: tuple) -> list:
    """WHAT: every multiset of 3 edges {i,j} (i<j) on template vertices 0..r-1 whose slot counts equal `mult`.
    Returned as a list of tuples of edges (edges may repeat)."""
    r = len(mult)
    pairs = [(i, j) for i in range(r) for j in range(i + 1, r)]
    out = []
    for combo in itertools.combinations_with_replacement(range(len(pairs)), 3):
        cnt = [0] * r
        for p in combo:
            i, j = pairs[p]
            cnt[i] += 1
            cnt[j] += 1
        if tuple(cnt) == tuple(mult):
            out.append(tuple(pairs[p] for p in combo))
    return out


def chi_table(templates: list) -> tuple:
    """WHAT: for every subset (bitmask) of the templates present, the Euler characteristic chi(Y) and the number of
    connected components c(Y) of Y = union of the simplices on the supports (sets of distinct edges) of those present."""
    supports = [frozenset(t) for t in templates]
    R = len(supports)
    chi = np.zeros(1 << R, dtype=np.int64)
    comp = np.zeros(1 << R, dtype=np.int64)
    for mask in range(1 << R):
        faces = set()
        for k in range(R):
            if mask >> k & 1:
                s = sorted(supports[k])
                for size in range(1, len(s) + 1):
                    for f in itertools.combinations(s, size):
                        faces.add(f)
        chi[mask] = sum((-1) ** (len(f) - 1) for f in faces)
        # components: union-find on vertices of Y (edges of layer 0) through the supports
        verts = sorted({e for f in faces for e in f})
        parent = {v: v for v in verts}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for k in range(R):
            if mask >> k & 1:
                s = sorted(supports[k])
                for e in s[1:]:
                    parent[find(e)] = find(s[0])
        comp[mask] = len({find(v) for v in verts})
    return chi, comp


SHAPES = [(1, 1, 1, 1, 1, 1), (2, 1, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2)]
TEMPL = {s: three_edge_templates(s) for s in SHAPES}
TABLES = {s: chi_table(TEMPL[s]) for s in SHAPES}


# ================================================================ one problem
def load(npz: Path) -> tuple:
    z = np.load(npz, allow_pickle=True)
    conns = np.asarray(z["conns"], dtype=np.int64)
    N = int(z["N"])
    return conns, N


def adjacency(conns: np.ndarray, N: int) -> np.ndarray:
    A = np.zeros((N, N), dtype=np.int64)
    e = conns[conns[:, 2] < 0]
    A[e[:, 0], e[:, 1]] = 1
    A[e[:, 1], e[:, 0]] = 1
    return A


def q_ee_matrix(A: np.ndarray) -> int:
    """WHAT: #C4 - #K4 by matrix algebra (part B)."""
    d = A.sum(1)
    A2 = A @ A
    tr4 = int(np.einsum("ij,ji->", A2, A2))
    c4 = (tr4 - 2 * int((d * d).sum()) + int(d.sum())) // 8
    Af = A.astype(np.float64)   # exact: entries of intermediate tensors stay below 2^53 for N <= 2^13
    hom_k4 = np.einsum("ab,ac,ad,bc,bd,cd->", Af, Af, Af, Af, Af, Af, optimize="optimal")
    k4 = int(round(hom_k4)) // 24
    return c4 - k4


def fibre_table(conns: np.ndarray, N: int, chunk: int = 2000) -> tuple:
    """WHAT: keys of all pairs (i <= j) as sorted 6-slot vectors (pad = N), encoded base N+1; returns unique keys and
    k_b (part C)."""
    m = len(conns)
    pad = np.where(conns < 0, N, conns)
    base = (N + 1) ** np.arange(5, -1, -1, dtype=np.int64)
    keys = []
    for s in range(0, m, chunk):
        I = np.arange(s, min(s + chunk, m))
        for i in I:
            J = np.arange(i, m)
            slots = np.concatenate([np.repeat(pad[i][None, :], len(J), 0), pad[J]], axis=1)
            slots.sort(axis=1)
            keys.append(slots @ base)
    keys = np.concatenate(keys)
    uk, kb = np.unique(keys, return_counts=True)
    return uk, kb


def decode(uk: np.ndarray, N: int) -> np.ndarray:
    out = np.zeros((len(uk), 6), dtype=np.int64)
    x = uk.copy()
    for t in range(5, -1, -1):
        out[:, t] = x % (N + 1)
        x //= (N + 1)
    return out


def euler_part(slots6: np.ndarray, A: np.ndarray) -> tuple:
    """WHAT: sum over 6-slot multidegrees of chi(Y_b) and of c(Y_b) (part D)."""
    chi_sum = 0
    comp_sum = 0
    # multiplicity pattern of each row (slots sorted)
    eq = slots6[:, 1:] == slots6[:, :-1]            # slots sorted, so a repeated input sits in adjacent slots
    neq = eq.sum(1)                                  # 0, 1, 2 or 3 repeated inputs (entries are at most 2)
    keep = np.concatenate([np.ones((len(slots6), 1), bool), ~eq], axis=1)
    mult2 = np.concatenate([eq, np.zeros((len(slots6), 1), bool)], axis=1)
    for shape in SHAPES:
        sel = neq == (6 - len(shape))
        if not sel.any():
            continue
        S, K, M = slots6[sel], keep[sel], mult2[sel]
        r = len(shape)
        vals = S[K].reshape(-1, r)                   # distinct inputs in increasing order
        mults = M[K].reshape(-1, r)                  # True where the input appears twice
        order = np.argsort(~mults, axis=1, kind="stable")   # inputs appearing twice first, then by value
        V = np.take_along_axis(vals, order, axis=1)
        mask = np.zeros(len(V), dtype=np.int64)
        for k, tmpl in enumerate(TEMPL[shape]):
            present = np.ones(len(V), dtype=bool)
            for (i, j) in tmpl:
                present &= A[V[:, i], V[:, j]] == 1
            mask |= present.astype(np.int64) << k
        chi, comp = TABLES[shape]
        chi_sum += int(chi[mask].sum())
        comp_sum += int(comp[mask].sum())
    return chi_sum, comp_sum


def check_problem(row: dict, npz: Path) -> dict:
    conns, N = load(npz)
    m = len(conns)
    s = row["toric_summary"]
    out = {"task": npz.stem, "type": row.get("type"), "n": row.get("n"), "N": N, "m": m}
    t0 = time.time()
    out["P_ok"] = m * (m + 1) // 2 == int(row["toric_pairs"])
    A = adjacency(conns, N)
    qee = q_ee_matrix(A)
    out["Qee_matrix"] = qee
    out["Qee_stored"] = int(s["quadratic_edge.edge"]) if "quadratic_edge.edge" in s else int(s["quadratic_edge"]["edge"])
    t1 = time.time()
    uk, kb = fibre_table(conns, N)
    sl = decode(uk, N)
    nslots = (sl < N).sum(1)
    Q = {k: int((kb[nslots == k] - 1).sum()) for k in (4, 5, 6)}
    out.update({"Q4": Q[4], "Q5": Q[5], "Q6": Q[6], "F": len(uk)})
    t2 = time.time()
    slots6 = sl[nslots == 6]
    chi_sum, comp_sum = euler_part(slots6, A)
    Qt = Q[4] + Q[5] + Q[6]
    out["signed_pred"] = -Qt - chi_sum
    out["S1_pred"] = Qt + comp_sum
    out["signed_stored"] = -int(s["total_sum_beta1"]) + int(s["total_sum_beta2"]) - int(s["total_sum_beta3"])
    out["S1_stored"] = int(s["total_sum_beta1"])
    out["sec_matrix"] = round(t1 - t0, 3)
    out["sec_pairs"] = round(t2 - t1, 3)
    out["sec_euler"] = round(time.time() - t2, 3)
    return out


def main() -> None:
    data = Path(sys.argv[1])
    rows = []
    for jf in sorted((data / "rows").glob("*.json")):
        row = json.load(open(jf))
        # flatten toric_summary keys the way the row stores them
        ts = row["toric_summary"]
        flat = {}
        for k, v in ts.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat[f"{k}.{k2}"] = v2
            else:
                flat[k] = v
        row["toric_summary"] = flat
        r = check_problem(row, data / "layer0" / (jf.stem + ".npz"))
        r["Qee_ok"] = r["Qee_matrix"] == r["Qee_stored"]
        r["Q_ok"] = (r["Q4"] == int(flat["quadratic_edge.edge"]) and r["Q5"] == int(flat["quadratic_edge.triangle"])
                     and r["Q6"] == int(flat["quadratic_triangle.triangle"]) and r["F"] == int(flat["total_multidegrees"]))
        r["signed_ok"] = r["signed_pred"] == r["signed_stored"]
        r["S1_ok"] = r["S1_pred"] == r["S1_stored"]
        rows.append(r)
        print(r["task"][:50], r["m"], r["P_ok"], r["Qee_ok"], r["Q_ok"], r["signed_ok"], r["S1_ok"], flush=True)
    import csv
    with open(sys.argv[2], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = ["P_ok", "Qee_ok", "Q_ok", "signed_ok", "S1_ok"]
    print({k: f"{sum(r[k] for r in rows)}/{len(rows)}" for k in keys})


if __name__ == "__main__":
    main()
