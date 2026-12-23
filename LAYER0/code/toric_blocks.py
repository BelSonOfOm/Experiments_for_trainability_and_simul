"""toric_blocks.py — F and X of layer 0 by blocks, Claude, 29 Nov 2026.

Targets as in toric_tn.py: F (footprints), X (sum of chi(Y_b) over 6-slot footprints); then Q = P - F, delta_2 = Q/P,
kappa_2 = (-Q - X)/F. The polynomial plan is toric_tn.build_plan(): sum over patterns of coef * hom(pattern) / |Aut|.
A pattern is a set of edges/triangles on k vertices; hom(pattern) is the product over its connected pieces (and N per
isolated vertex). A connected piece maps into one connected block of layer 0, so
   hom(piece) = sum over blocks B of hom(piece, B).
  - B complete (every pair and triple of B present): hom(piece, B) = sum over partitions pi of the piece's vertices whose
    parts contain no two vertices of a common connection, of n(n-1)...(n-|pi|+1), n = |B| (the chromatic polynomial of
    the piece's "share a connection" graph at n; Stanley, EC I, Sec. 3.11 / Birkhoff).
  - B partial: the generic join (join_count.py) on B's connections.
Layer 0 must be closed (a triangle's edges present: Cech); checked, and the plan relies on it.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import join_count as jc
import toric_tn
import toric_missing as tm


def set_partitions(items):
    yield from tm.set_partitions(items)


def complete_count(k: int, conns: tuple, n: int) -> int:
    """WHAT: homs of a connected piece into the complete 2-skeleton on n inputs."""
    conflict = set()
    for c in conns:
        for a, b in itertools.combinations(c, 2):
            conflict.add((min(a, b), max(a, b)))
    tot = 0
    for part in set_partitions(list(range(k))):
        ok = all(not any((min(a, b), max(a, b)) in conflict for a, b in itertools.combinations(B, 2)) for B in part)
        if ok:
            ff = 1
            for i in range(len(part)):
                ff *= (n - i)
            tot += ff
    return tot


QMAX = 8    # witness-class route when a partial block has at most this many classes (cost about q^6 per piece) and they halve it


class Blocks:
    def __init__(self, conns: np.ndarray, N: int, W: np.ndarray | None = None):
        self.N = N
        e = np.sort(conns[conns[:, 2] < 0][:, :2], axis=1)
        t = np.sort(conns[conns[:, 2] >= 0], axis=1)
        Em = np.zeros((N, N), bool)
        Em[e[:, 0], e[:, 1]] = Em[e[:, 1], e[:, 0]] = True
        if len(t):
            assert Em[t[:, 0], t[:, 1]].all() and Em[t[:, 0], t[:, 2]].all() and Em[t[:, 1], t[:, 2]].all(), \
                "layer 0 is not closed under faces"
        nc, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)),
                                       directed=False)
        self.blocks = []
        for b in range(nc):
            S = np.where(lab == b)[0]
            n = len(S)
            if n < 2:
                continue
            rel = -np.ones(N, np.int64)
            rel[S] = np.arange(n)
            eb = rel[e[lab[e[:, 0]] == b]]
            tb = rel[t[lab[t[:, 0]] == b]] if len(t) else np.zeros((0, 3), np.int64)
            complete = len(eb) == math.comb(n, 2) and len(tb) == math.comb(n, 3)
            Q = None
            if not complete and W is not None:
                Q = witness_classes(W[:, S], QMAX)
            self.blocks.append({"n": n, "complete": complete, "Q": Q,
                                "R": None if (complete or Q is not None) else jc.Relation(eb, tb, n),
                                "density": (len(eb) + len(tb)) / (math.comb(n, 2) + math.comb(n, 3))})


def evaluate(conns: np.ndarray, N: int, verbose: bool = False, W: np.ndarray | None = None) -> dict:
    B = Blocks(conns, N, W)
    plan = toric_tn.build_plan()
    cache, plans = {}, {}
    timing = {"complete": 0.0, "partial": 0.0}

    def hom_piece(k, cs):
        key = tm.canon_small(k, cs)
        if key in cache:
            return cache[key]
        tot = 0
        for blk in B.blocks:
            t0 = time.time()
            if blk["complete"]:
                tot += complete_count(key[0], key[1], blk["n"])
                timing["complete"] += time.time() - t0
            elif blk["Q"] is not None:
                tot += quotient_count(key[0], key[1], blk["Q"])
                timing["complete"] += time.time() - t0
            else:
                tot += jc.hom(key[0], key[1], blk["R"], plans)
                dt = time.time() - t0
                timing["partial"] += dt
                if verbose and dt > 5:
                    print("   piece", key, "block", blk["n"], "%.1fs" % dt, flush=True)
        cache[key] = tot
        return tot

    res = {"F": 0, "X": 0}
    for (name, ns, mult), (aut, acc) in plan.items():
        s = 0
        for (k, cs), coef in acc.items():
            h = N ** (k - len({v for c in cs for v in c}))
            for kk, cc in tm.components(k, cs):
                h *= hom_piece(kk, cc)
                if h == 0:
                    break
            s += coef * h
        assert s % aut == 0
        res[name] += s // aut
    res["blocks"] = [(b["n"], b["complete"], None if b["Q"] is None else len(b["Q"]["sizes"]), round(b["density"], 3))
                     for b in B.blocks]
    res["seconds_complete"], res["seconds_partial"] = round(timing["complete"], 2), round(timing["partial"], 2)
    return res


# ================================================================ witness classes (exact compression of a block)
# Layer 0 is the 2-skeleton of the union of the simplices on the witness sets S_z = {v : D(z, v) <= r*} (intrinsic Cech,
# Chazal, de Silva & Oudot 2014; rebuilt exactly from D on the test problems). Inputs with the same witnesses are
# interchangeable, so a pattern's homs are counted on classes: for psi assigning pattern vertices to classes, every
# connection needs a common witness for its classes, and inside class i the vertices sent there must take distinct
# inputs wherever they share a connection: chi(H[psi^-1(i)], s_i) ways (the chromatic polynomial of the "share a
# connection" graph at the class size s_i).
from numba import njit


from functools import lru_cache


@lru_cache(maxsize=None)
def _npart_table(k: int, conns: tuple) -> tuple:
    """WHAT: for every mask of the piece's vertices, {number of parts: number of partitions into conflict-free parts}."""
    conflict = set()
    for c in conns:
        for a, b in itertools.combinations(c, 2):
            conflict.add((min(a, b), max(a, b)))
    out = [None]
    for mask in range(1, 1 << k):
        vs = [v for v in range(k) if mask >> v & 1]
        npart = {}
        for part in set_partitions(vs):
            if all(not any((min(a, b), max(a, b)) in conflict for a, b in itertools.combinations(B, 2)) for B in part):
                npart[len(part)] = npart.get(len(part), 0) + 1
        out.append(npart)
    return tuple(out)


def chi_values(k: int, conns: tuple, sizes: np.ndarray) -> np.ndarray:
    """WHAT: table [mask, class] = number of maps of the vertices in mask into s_class inputs, distinct on conflicts."""
    tab = _npart_table(k, conns)
    out = np.zeros((1 << k, len(sizes)), dtype=np.int64)
    out[0, :] = 1
    for mask in range(1, 1 << k):
        for j, s in enumerate(sizes):
            tot = 0
            for p, cnt in tab[mask].items():
                ff = 1
                for i in range(p):
                    ff *= (int(s) - i)
                tot += cnt * ff
            out[mask, j] = tot
    return out


def _chi_values_unused(k: int, conns: tuple, sizes: np.ndarray) -> np.ndarray:
    conflict = set()
    for c in conns:
        for a, b in itertools.combinations(c, 2):
            conflict.add((min(a, b), max(a, b)))
    out = np.zeros((1 << k, len(sizes)), dtype=np.int64)
    for mask in range(1, 1 << k):
        vs = [v for v in range(k) if mask >> v & 1]
        npart = {}
        for part in set_partitions(vs):
            if all(not any((min(a, b), max(a, b)) in conflict for a, b in itertools.combinations(B, 2)) for B in part):
                npart[len(part)] = npart.get(len(part), 0) + 1
        for j, s in enumerate(sizes):
            tot = 0
            for p, cnt in npart.items():
                ff = 1
                for i in range(p):
                    ff *= (int(s) - i)
                tot += cnt * ff
            out[mask, j] = tot
    out[0, :] = 1
    return out


@njit(cache=True)
def _quot_dfs(pos, k, assign, q, check_ptr, check_kind, check_a, check_b, check_c, PE, PT, chi):
    if pos == k:
        w = 1
        used = np.zeros(k, dtype=np.int64)
        for v in range(k):
            if used[v]:
                continue
            mask = 0
            for u in range(v, k):
                if assign[u] == assign[v]:
                    mask |= 1 << u
                    used[u] = 1
            w *= chi[mask, assign[v]]
            if w == 0:
                return 0
        return w
    total = 0
    for i in range(q):
        assign[pos] = i
        ok = True
        for j in range(check_ptr[pos], check_ptr[pos + 1]):
            if check_kind[j] == 0:
                if not PE[assign[check_a[j]], assign[check_b[j]]]:
                    ok = False
                    break
            else:
                if not PT[assign[check_a[j]], assign[check_b[j]], assign[check_c[j]]]:
                    ok = False
                    break
        if ok:
            total += _quot_dfs(pos + 1, k, assign, q, check_ptr, check_kind, check_a, check_b, check_c, PE, PT, chi)
    return total


def quotient_count(k: int, conns: tuple, Q: dict) -> int:
    """WHAT: homs of a connected piece into a block, through its witness classes Q (sizes, PE, PT)."""
    # each connection is checked when its last vertex (in order 0..k-1) is assigned
    checks = [[] for _ in range(k)]
    for c in conns:
        last = max(c)
        if len(c) == 2:
            checks[last].append((0, c[0], c[1], -1))
        else:
            checks[last].append((1, c[0], c[1], c[2]))
    ptr = np.zeros(k + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(x) for x in checks])
    flat = [x for xs in checks for x in xs] or [(0, 0, 0, 0)]
    arr = np.array(flat, dtype=np.int64)
    chi = chi_values(k, conns, Q["sizes"])
    assign = np.zeros(k, dtype=np.int64)
    return int(_quot_dfs(0, k, assign, len(Q["sizes"]), ptr, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
                         Q["PE"], Q["PT"], chi))


def witness_classes(W_block: np.ndarray, qmax: int | None = None) -> dict | None:
    """WHAT: classes of a block's inputs by witness set (columns of W restricted to the block), sizes, and which
    pairs/triples of classes share a witness (a class shares one with itself: its own input is a witness)."""
    rows, inv, sizes = np.unique(W_block.T, axis=0, return_inverse=True, return_counts=True)
    if qmax is not None and (len(rows) > qmax or 2 * len(rows) > W_block.shape[1]):
        return None
    R = rows.astype(np.int64)
    PE = (R @ R.T) > 0
    q = len(R)
    PT = np.zeros((q, q, q), dtype=np.bool_)
    for i in range(q):
        PT[i] = ((R * R[i]) @ R.T) > 0
    return {"sizes": sizes.astype(np.int64), "PE": PE, "PT": PT, "inv": inv.ravel()}
