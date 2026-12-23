"""toric_enum.py — F and X of layer 0 by enumerating every set of at most six inputs once, Claude, 29 Nov 2026.

WHAT: F = number of footprints (distinct sums of two connections) and X = sum over 6-slot footprints of chi(Y_b);
then Q = P - F, delta_2 = Q/P, kappa_2 = (-Q - X)/F (READINGS_LOCKED.md; identity checked 159/159 by
toric_patterns_check.py).
HOW: a multidegree b is a set V of r inputs (2 <= r <= 6) together with which of them appear twice (its shape). For
each V, the presence of every edge and triangle on V is looked up once (dense 0/1 arrays). For each shape and each
choice of the doubled inputs: b is a footprint iff one of its two-connection factorisations is present (F += 1), and
for 6-slot b, X += chi(Y_b), read from a table indexed by which three-edge factorisations are present (the table of
toric_patterns_check.py: Euler characteristic of the union of their simplices; Miller & Sturmfels Thm 9.2 with
facts (a)-(c) of toric_complete.py, Euler-Poincare). Every b is visited exactly once: no pair of connections is
enumerated and nothing is stored. Cost: about C(N,6) * 35 lookups; independent over the smallest input of V, so the
work is split across cores (numba prange) and across machines (ranges of the smallest input).
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from numba import njit, prange

import toric_missing as tm                     # factorisations(), conn_list()
import toric_patterns_check as pc              # three_edge_templates(), chi_table()

SHAPES_BY_R = {}
for ns, shapes in tm.SHAPES.items():
    for mult in shapes:
        SHAPES_BY_R.setdefault(len(mult), []).append((ns, mult))


def shape_tables(r: int) -> dict:
    """WHAT: flat arrays describing, for every shape with r distinct inputs, its factorisations in terms of the
    connections on r positions, for every choice of which positions are doubled."""
    conns = tm.conn_list(r)
    cidx = {c: i for i, c in enumerate(conns)}
    rows = []                                  # one row per (shape, doubled-positions choice)
    f2_all, f3_all, chi_all = [], [], []
    shape_ids = []
    for s_id, (ns, mult) in enumerate(SHAPES_BY_R[r]):
        d = sum(1 for m in mult if m == 2)
        sizes = {4: (2, 2), 5: (2, 3), 6: (3, 3)}[ns]
        f2 = tm.factorisations(mult, sizes)                      # template labels: doubled first (mult sorted desc)
        f3 = pc.three_edge_templates(mult) if ns == 6 else []
        chi, _ = pc.chi_table(f3) if ns == 6 else (np.zeros(1, np.int64), None)
        for dpos in itertools.combinations(range(r), d):
            spos = [p for p in range(r) if p not in dpos]
            lab = list(dpos) + spos                              # template label t -> position lab[t]
            def mp(c):
                return cidx[tuple(sorted(lab[v] for v in c))]
            rows.append((s_id, ns, [[mp(c) for c in f] for f in f2], [[mp(e) for e in M] for M in f3], len(chi_all)))
        chi_all.append(chi.astype(np.int64))
        shape_ids.append((ns, mult))
    nr = len(rows)
    max_f2 = max(len(r_[2]) for r_ in rows)
    max_f3 = max(1, max(len(r_[3]) for r_ in rows))
    F2 = -np.ones((nr, max_f2, 2), np.int64)
    F3 = -np.ones((nr, max_f3, 3), np.int64)
    meta = np.zeros((nr, 4), np.int64)                           # shape id, ns, number of f2, number of f3
    chi_off = np.zeros(nr, np.int64)
    offs = np.cumsum([0] + [len(c) for c in chi_all])
    for i, (s_id, ns, f2, f3, ci) in enumerate(rows):
        for j, f in enumerate(f2):
            F2[i, j, 0] = f[0]
            F2[i, j, 1] = f[1] if len(f) > 1 else f[0]
        for j, M in enumerate(f3):
            F3[i, j, :len(M)] = M
            for t in range(len(M), 3):
                F3[i, j, t] = M[0]
        meta[i] = (s_id, ns, len(f2), len(f3))
        chi_off[i] = offs[ci]
    pos = -np.ones((len(conns), 3), np.int64)
    for i, c in enumerate(conns):
        pos[i, :len(c)] = c
    return {"r": r, "pos": pos, "F2": F2, "F3": F3, "meta": meta, "chi_off": chi_off,
            "chi": np.concatenate(chi_all), "shapes": shape_ids}


@njit(cache=True)
def _next_comb(idx, k, n):
    """WHAT: next k-combination of range(start..n-1) in idx (lexicographic); False when exhausted."""
    i = k - 1
    while i >= 0 and idx[i] == n - k + i:
        i -= 1
    if i < 0:
        return False
    idx[i] += 1
    for j in range(i + 1, k):
        idx[j] = idx[j - 1] + 1
    return True


@njit(parallel=True, cache=True)
def _count_r(r, N, firsts, E, T, pos, F2, F3, meta, chi_off, chi, nshape):
    out = np.zeros((len(firsts), nshape, 2), np.int64)          # [first input, shape, (F, X)]
    nconn = pos.shape[0]
    for fi in prange(len(firsts)):
        a = firsts[fi]
        V = np.empty(r, np.int64)
        V[0] = a
        pres = np.zeros(nconn, np.uint8)
        rest = r - 1
        m = N - a - 1
        if m < rest:
            continue
        idx = np.arange(rest)
        go = True
        while go:
            for t in range(rest):
                V[t + 1] = a + 1 + idx[t]
            for c in range(nconn):
                if pos[c, 2] < 0:
                    pres[c] = E[V[pos[c, 0]], V[pos[c, 1]]]
                else:
                    pres[c] = T[V[pos[c, 0]], V[pos[c, 1]], V[pos[c, 2]]]
            for row in range(meta.shape[0]):
                sid, ns, n2, n3 = meta[row, 0], meta[row, 1], meta[row, 2], meta[row, 3]
                ok = False
                for j in range(n2):
                    if pres[F2[row, j, 0]] and pres[F2[row, j, 1]]:
                        ok = True
                        break
                if not ok:
                    continue
                out[fi, sid, 0] += 1
                if ns == 6:
                    m3 = 0
                    for j in range(n3):
                        if pres[F3[row, j, 0]] and pres[F3[row, j, 1]] and pres[F3[row, j, 2]]:
                            m3 |= 1 << j
                    out[fi, sid, 1] += chi[chi_off[row] + m3]
            go = _next_comb(idx, rest, m) if rest > 0 else False
    return out


TABLES = {}


def tensors(conns: np.ndarray, N: int) -> tuple:
    E = np.zeros((N, N), np.uint8)
    e = conns[conns[:, 2] < 0]
    E[e[:, 0], e[:, 1]] = E[e[:, 1], e[:, 0]] = 1
    T = np.zeros((N, N, N), np.uint8)
    t = np.sort(conns[conns[:, 2] >= 0], axis=1)
    for p in itertools.permutations(range(3)):
        T[t[:, p[0]], t[:, p[1]], t[:, p[2]]] = 1
    return E, T


def evaluate(conns: np.ndarray, N: int, firsts: np.ndarray | None = None) -> dict:
    """WHAT: F and X (summed over the given smallest inputs; all inputs by default), exactly."""
    E, T = tensors(conns, N)
    if firsts is None:
        # interleaved so that numba's contiguous chunks give every thread a similar share (small first inputs carry
        # most of the sets)
        import numba
        nt = max(1, numba.get_num_threads())
        firsts = np.concatenate([np.arange(t, N, nt) for t in range(nt)]).astype(np.int64)
    res = {"F": 0, "X": 0, "by_r_seconds": {}}
    for r in range(2, 7):
        if r not in TABLES:
            TABLES[r] = shape_tables(r)
        tb = TABLES[r]
        t0 = time.time()
        out = _count_r(r, N, firsts, E, T, tb["pos"], tb["F2"], tb["F3"], tb["meta"], tb["chi_off"], tb["chi"],
                       len(tb["shapes"]))
        res["by_r_seconds"][r] = round(time.time() - t0, 2)
        res["F"] += int(out[:, :, 0].sum())
        res["X"] += int(out[:, :, 1].sum())
    return res


# ================================================================ by blocks
def evaluate_blocks(conns: np.ndarray, N: int, verbose: bool = False) -> dict:
    """WHAT: F and X of the whole layer from its connected blocks.
    A connection lies inside one block, so a footprint of two connections from different blocks i and j has exactly
    one factorisation and no three-edge factorisation (its inputs split 3+3, 2+3 or 2+2 across the blocks, and a
    three-edge factorisation would need edges inside blocks covering an odd part): those footprints number
    sum_{i<j} m_i m_j and add nothing to X. Inside a block: the closed form of toric_blocks.py when the block is
    complete, else the enumeration above on the block alone."""
    import toric_blocks as tbk
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = conns[conns[:, 2] < 0]
    nc, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)), directed=False)
    blk_of_conn = lab[conns[:, 0]]
    F = X = 0
    ms = []
    info = []
    for b in range(nc):
        sel = blk_of_conn == b
        m_b = int(sel.sum())
        if m_b == 0:
            continue
        S = np.where(lab == b)[0]
        n = len(S)
        rel = -np.ones(N, np.int64)
        rel[S] = np.arange(n)
        cb = conns[sel].copy()
        cb[cb >= 0] = rel[cb[cb >= 0]]
        ne = int((cb[:, 2] < 0).sum())
        complete = ne == math.comb(n, 2) and (m_b - ne) == math.comb(n, 3)
        t0 = time.time()
        r = tbk.evaluate(cb, n) if complete else evaluate(cb, n)
        F += r["F"]
        X += r["X"]
        ms.append(m_b)
        info.append((n, complete, round(time.time() - t0, 2)))
        if verbose:
            print("  block", n, "complete" if complete else "enumerated", "%.1fs" % (time.time() - t0), flush=True)
    ms = np.array(ms, dtype=object)
    cross = (sum(ms) ** 2 - sum(x * x for x in ms)) // 2 if len(ms) else 0
    return {"F": F + int(cross), "X": X, "blocks": info}
