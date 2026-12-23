"""toric_complete.py — the toric summaries of layer 0 at r*, complete, for any problem, split into shards for a cluster.

WHAT THIS FILE DOES (Charbel, 19 Nov 2026, 12:32-12:41: "complete form ... bigger computer"; LAYER0/LOG.md)
Connections: layer 0's edges and triangles at r* (the one-vertex connections are left out, Charbel 9 Nov 16:22). For
every multidegree b that is a sum of two connections (at most 6 inputs, entries at most 2, which every such sum
satisfies), this file computes, exactly:
  1. k_b, the number of ways b splits into two connections (the fibre table), and from it the quadratic relations
     t_e t_f = t_e' t_f' by type, sum over b of (k_b - 1), the same count as toric_summaries.quadratic_from_scratch;
  2. the local Betti numbers beta_{i,b} = dim H~_{i-1}(K^b; Q) (Aramova-Herzog 1996; Briales-Campillo-Marijuan-Pison
     1998; Miller & Sturmfels, Combinatorial Commutative Algebra, Thm 9.2), with K^b = {F : b - sum_F a_e lies in the
     semigroup}. Facts used, from that definition (checked below against toric_summaries.betti_engine):
       (a) a set F is a face exactly when it lies inside the support of some factorisation of b, so K^b is the complex
           whose facets are the supports of the factorisations of b;
       (b) b covering 4 slots splits only as edge + edge, 5 slots only as edge + triangle, 6 slots as triangle +
           triangle or as edge + edge + edge (no connection has one vertex);
       (c) two different two-connection factorisations share no connection, and no face mixes them, so when b has no
           three-edge factorisation K^b is k_b separate simplices: beta_{1,b} = k_b - 1 and every other beta is 0;
       (d) only b covering 6 slots with a three-edge factorisation needs homology, done here exactly over GF(p),
           p = 2^31 - 1 (the same ranks as over Q unless the complex has p-torsion; these complexes have a few dozen
           faces).
     Sums of three connections are not examined (19 Nov 12:32: about 10^16 triples on 3-SAT at r*).
OUTPUT per problem (aggregated, since dense problems have ~10^11 multidegrees): for each number of slots (4, 5, 6) and
number of inputs (2 to 6): the number of multidegrees, and for i = 1, 2, 3 the number with beta_{i,b} != 0, the sum and
the maximum of beta_{i,b}; the quadratic counts by type; with --rows, also every nonzero beta_{i,b} (small problems).
SHARDS: shard s of K takes the first connections a = s, s + K, s + 2K, ... and every c >= a; each b is counted once,
by its lexicographically smallest factorisation. Shards are independent; `combine` merges them (sums; maxima by max).
Run (from LAYER0/code):  python3 toric_complete.py checks
                         python3 toric_complete.py shard TASK I K [--rows]     (layer 0 from results/dataset/layer0/)
                         python3 toric_complete.py combine TASK K
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "toric_complete"
P_MOD = 2147483647
MAXF = 512           # factorisations kept per multidegree (the most seen on the test problems is far below)


# ================================================================ data structures
def prepare(conns: list, N: int) -> dict:
    """WHAT: arrays for the numba kernels. conns: tuples of 2 or 3 sorted input indices."""
    m = len(conns)
    C = np.full((m, 3), -1, dtype=np.int64)
    sz = np.zeros(m, dtype=np.int64)
    for j, c in enumerate(conns):
        c = tuple(sorted(c))
        C[j, :len(c)] = c
        sz[j] = len(c)
    edge_idx = np.full((N, N), -1, dtype=np.int64)
    tri_list = []
    for j in range(m):
        if sz[j] == 2:
            u, v = C[j, 0], C[j, 1]
            edge_idx[u, v] = edge_idx[v, u] = j
        else:
            tri_list.append(((C[j, 0] * N + C[j, 1]) * N + C[j, 2], j))
    tri_list.sort()
    tri_codes = np.array([t for t, _ in tri_list], dtype=np.int64)
    tri_ids = np.array([j for _, j in tri_list], dtype=np.int64)
    return {"C": C, "sz": sz, "edge_idx": edge_idx, "tri_codes": tri_codes, "tri_ids": tri_ids, "N": N, "m": m}


@njit
def _tri_id(u, v, w, N, tri_codes, tri_ids):
    code = (u * N + v) * N + w
    i = np.searchsorted(tri_codes, code)
    if i < tri_codes.shape[0] and tri_codes[i] == code:
        return tri_ids[i]
    return -1


# ================================================================ homology of a small complex given by its facets
@njit
def _inv(a):
    # modular inverse by Fermat (P_MOD prime)
    r, b, e = 1, a % 2147483647, 2147483645
    while e:
        if e & 1:
            r = (r * b) % 2147483647
        b = (b * b) % 2147483647
        e >>= 1
    return r


@njit
def _rank_mod(A):
    p = 2147483647
    A = A.copy()
    rows, cols = A.shape
    r = 0
    for col in range(cols):
        piv = -1
        for i in range(r, rows):
            if A[i, col] % p != 0:
                piv = i
                break
        if piv < 0:
            continue
        for j in range(cols):
            A[r, j], A[piv, j] = A[piv, j], A[r, j]
        inv = _inv(A[r, col] % p)
        for j in range(cols):
            A[r, j] = (A[r, j] % p) * inv % p
        for i in range(rows):
            if i != r and A[i, col] % p != 0:
                f = A[i, col] % p
                for j in range(cols):
                    A[i, j] = (A[i, j] - f * A[r, j]) % p
        r += 1
        if r == rows:
            break
    return r


@njit
def homology_from_facets(F, nf):
    """WHAT: reduced Betti numbers (h~0, h~1, h~2) of the complex whose facets are the rows F[:nf] (vertex ids, -1 pad,
    at most 3 vertices each). HOW: vertices, edges, triangles of the faces; ranks of the boundary maps over GF(p)."""
    # vertices
    vid = np.full(3 * nf, -1, dtype=np.int64)
    V = 0
    for f in range(nf):
        for t in range(3):
            x = F[f, t]
            if x < 0:
                continue
            seen = False
            for q in range(V):
                if vid[q] == x:
                    seen = True
                    break
            if not seen:
                vid[V] = x
                V += 1
    loc = np.full((nf, 3), -1, dtype=np.int64)
    for f in range(nf):
        for t in range(3):
            x = F[f, t]
            if x < 0:
                continue
            for q in range(V):
                if vid[q] == x:
                    loc[f, t] = q
                    break
    # edges and triangles
    em = np.full((V, V), -1, dtype=np.int64)
    eu = np.empty(3 * nf, dtype=np.int64)
    ev = np.empty(3 * nf, dtype=np.int64)
    E = 0
    tri = np.empty((nf, 3), dtype=np.int64)
    T = 0
    for f in range(nf):
        k = 0
        vs = np.empty(3, dtype=np.int64)
        for t in range(3):
            if loc[f, t] >= 0:
                vs[k] = loc[f, t]
                k += 1
        vs[:k].sort()
        for a in range(k):
            for b in range(a + 1, k):
                x, y = vs[a], vs[b]
                if em[x, y] < 0:
                    em[x, y] = E
                    eu[E] = x
                    ev[E] = y
                    E += 1
        if k == 3:
            dup = False
            for q in range(T):
                if tri[q, 0] == vs[0] and tri[q, 1] == vs[1] and tri[q, 2] == vs[2]:
                    dup = True
                    break
            if not dup:
                tri[T, 0], tri[T, 1], tri[T, 2] = vs[0], vs[1], vs[2]
                T += 1
    r1 = 0
    if E > 0:
        D1 = np.zeros((V, E), dtype=np.int64)
        for e in range(E):
            D1[eu[e], e] = 2147483646      # -1 mod p
            D1[ev[e], e] = 1
        r1 = _rank_mod(D1)
    r2 = 0
    if T > 0:
        D2 = np.zeros((E, T), dtype=np.int64)
        for t in range(T):
            a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
            D2[em[b, c], t] = 1
            D2[em[a, c], t] = 2147483646
            D2[em[a, b], t] = 1
        r2 = _rank_mod(D2)
    return V - 1 - r1, E - r1 - r2, T - r2


# ================================================================ the scan
@njit
def _three_edge(S, mult, nS, edge_idx, out, nout):
    """WHAT: every multiset of three edges summing to the multidegree (S[:nS], mult), once each, appended to out
    (edge ids, sorted); returns the new count. HOW: always cover the smallest vertex still needed; partners of one
    vertex taken in non-decreasing order, so each multiset is produced once."""
    rem = mult.copy()
    chosen = np.empty(3, dtype=np.int64)
    # explicit stack over (depth, vertex index, partner index lower bound)
    return _rec(S, rem, nS, edge_idx, chosen, 0, -1, -1, out, nout)


@njit
def _rec(S, rem, nS, edge_idx, chosen, depth, last_v, last_w, out, nout):
    # smallest vertex still needed
    v = -1
    for q in range(nS):
        if rem[q] > 0:
            v = q
            break
    if v < 0:
        if depth == 3 and nout < out.shape[0]:
            e0, e1, e2 = chosen[0], chosen[1], chosen[2]
            # sort the three ids
            if e0 > e1:
                e0, e1 = e1, e0
            if e1 > e2:
                e1, e2 = e2, e1
            if e0 > e1:
                e0, e1 = e1, e0
            out[nout, 0], out[nout, 1], out[nout, 2] = e0, e1, e2
            nout += 1
        return nout
    if depth == 3:
        return nout
    start = v + 1
    if last_v == v:
        start = last_w           # same vertex as the previous edge: partner index not smaller
    for w in range(start, nS):
        if rem[w] > 0 and w != v:
            e = edge_idx[S[v], S[w]]
            if e >= 0:
                rem[v] -= 1
                rem[w] -= 1
                chosen[depth] = e
                nout = _rec(S, rem, nS, edge_idx, chosen, depth + 1, v, w, out, nout)
                rem[v] += 1
                rem[w] += 1
    return nout


@njit
def scan(C, sz, edge_idx, tri_codes, tri_ids, N, firsts, rows_max):
    """WHAT: for each a in firsts and c >= a: the multidegree b = a + c, counted only from its smallest factorisation;
    k_b, three-edge factorisations, local Betti numbers; aggregated. RETURNS agg (deg 4..6, inputs 0..6, 7 columns:
    count, nnz1, sum1, max1, nnz2, sum2, max2 ... see below), Q (quadratic counts by degree), and up to rows_max rows
    (a, c, i, beta) of nonzero beta for small problems."""
    m = C.shape[0]
    agg = np.zeros((7, 7, 10), dtype=np.int64)    # [deg, |S|, (count, nnz1, sum1, max1, nnz2, sum2, max2, nnz3, sum3, max3)]
    Q = np.zeros(7, dtype=np.int64)
    rows = np.zeros((rows_max, 4), dtype=np.int64)
    nrows = 0
    slots = np.empty(6, dtype=np.int64)
    S = np.empty(6, dtype=np.int64)
    mult = np.empty(6, dtype=np.int64)
    pairs = np.empty((MAXF, 2), dtype=np.int64)
    trip = np.empty((MAXF, 3), dtype=np.int64)
    F = np.empty((2 * MAXF, 3), dtype=np.int64)
    rr = np.empty(3, dtype=np.int64)
    for ai in range(firsts.shape[0]):
        a = firsts[ai]
        for c in range(a, m):
            # multidegree
            ns = 0
            for t in range(sz[a]):
                slots[ns] = C[a, t]
                ns += 1
            for t in range(sz[c]):
                slots[ns] = C[c, t]
                ns += 1
            for t in range(1, ns):                      # insertion sort of at most 6 slots, no allocation
                x0 = slots[t]
                q = t - 1
                while q >= 0 and slots[q] > x0:
                    slots[q + 1] = slots[q]
                    q -= 1
                slots[q + 1] = x0
            sl = slots
            nS = 0
            for t in range(ns):
                if nS > 0 and S[nS - 1] == sl[t]:
                    mult[nS - 1] += 1
                else:
                    S[nS] = sl[t]
                    mult[nS] = 1
                    nS += 1
            deg = ns
            # two-connection factorisations (p <= q)
            k = 0
            canonical = True
            if deg == 4:
                for x in range(nS):
                    for y in range(x + 1, nS):
                        e1 = edge_idx[S[x], S[y]]
                        if e1 < 0:
                            continue
                        mult[x] -= 1
                        mult[y] -= 1
                        # remainder: two distinct vertices of multiplicity 1
                        r0, r1, bad, cnt = -1, -1, False, 0
                        for q in range(nS):
                            if mult[q] < 0:
                                bad = True
                            elif mult[q] == 1:
                                if r0 < 0:
                                    r0 = q
                                else:
                                    r1 = q
                                cnt += 1
                            elif mult[q] == 2:
                                bad = True
                        mult[x] += 1
                        mult[y] += 1
                        if bad or cnt != 2:
                            continue
                        e2 = edge_idx[S[r0], S[r1]]
                        if e2 < 0 or e2 < e1:
                            continue
                        if e1 < a or (e1 == a and e2 < c):
                            canonical = False
                            break
                        pairs[k, 0], pairs[k, 1] = e1, e2
                        k += 1
                    if not canonical:
                        break
            elif deg == 5:
                for x in range(nS):
                    for y in range(x + 1, nS):
                        for z in range(y + 1, nS):
                            tid = _tri_id(S[x], S[y], S[z], N, tri_codes, tri_ids)
                            if tid < 0:
                                continue
                            mult[x] -= 1
                            mult[y] -= 1
                            mult[z] -= 1
                            r0, r1, bad, cnt = -1, -1, False, 0
                            for q in range(nS):
                                if mult[q] < 0 or mult[q] == 2:
                                    bad = True
                                elif mult[q] == 1:
                                    if r0 < 0:
                                        r0 = q
                                    else:
                                        r1 = q
                                    cnt += 1
                            mult[x] += 1
                            mult[y] += 1
                            mult[z] += 1
                            if bad or cnt != 2:
                                continue
                            e2 = edge_idx[S[r0], S[r1]]
                            if e2 < 0:
                                continue
                            p0, p1 = min(tid, e2), max(tid, e2)
                            if p0 < a or (p0 == a and p1 < c):
                                canonical = False
                                break
                            pairs[k, 0], pairs[k, 1] = p0, p1
                            k += 1
                        if not canonical:
                            break
                    if not canonical:
                        break
            else:
                for x in range(nS):
                    for y in range(x + 1, nS):
                        for z in range(y + 1, nS):
                            t1 = _tri_id(S[x], S[y], S[z], N, tri_codes, tri_ids)
                            if t1 < 0:
                                continue
                            mult[x] -= 1
                            mult[y] -= 1
                            mult[z] -= 1
                            bad, cnt = False, 0
                            for q in range(nS):
                                if mult[q] < 0 or mult[q] == 2:
                                    bad = True
                                elif mult[q] == 1:
                                    if cnt < 3:
                                        rr[cnt] = S[q]
                                    cnt += 1
                            mult[x] += 1
                            mult[y] += 1
                            mult[z] += 1
                            if bad or cnt != 3:
                                continue
                            t2 = _tri_id(rr[0], rr[1], rr[2], N, tri_codes, tri_ids)
                            if t2 < 0 or t2 < t1:
                                continue
                            if t1 < a or (t1 == a and t2 < c):
                                canonical = False
                                break
                            pairs[k, 0], pairs[k, 1] = t1, t2
                            k += 1
                        if not canonical:
                            break
                    if not canonical:
                        break
            # canonical: (a, c) must be the smallest factorisation
            for q in range(k):
                if pairs[q, 0] < a or (pairs[q, 0] == a and pairs[q, 1] < c):
                    canonical = False
                    break
            if not canonical:
                continue
            nt = 0
            if deg == 6:
                nt = _three_edge(S, mult, nS, edge_idx, trip, 0)
            if deg <= 6:
                Q[deg] += k - 1
            if nt == 0:
                b1, b2, b3 = k - 1, 0, 0
            else:
                nf = 0
                for q in range(k):
                    F[nf, 0] = pairs[q, 0]
                    F[nf, 1] = pairs[q, 1] if pairs[q, 1] != pairs[q, 0] else -1
                    F[nf, 2] = -1
                    nf += 1
                for q in range(nt):
                    e0, e1, e2 = trip[q, 0], trip[q, 1], trip[q, 2]
                    F[nf, 0] = e0
                    F[nf, 1] = e1 if e1 != e0 else -1
                    F[nf, 2] = e2 if (e2 != e1 and e2 != e0) else -1
                    nf += 1
                b1, b2, b3 = homology_from_facets(F, nf)
            g = agg[deg, nS]
            g[0] += 1
            bs = (b1, b2, b3)
            for i in range(3):
                bi = bs[i]
                if bi != 0:
                    g[1 + 3 * i] += 1
                    g[2 + 3 * i] += bi
                    if bi > g[3 + 3 * i]:
                        g[3 + 3 * i] = bi
                    if nrows < rows_max:
                        rows[nrows, 0], rows[nrows, 1], rows[nrows, 2], rows[nrows, 3] = a, c, i + 1, bi
                        nrows += 1
    return agg, Q, rows[:nrows]


COLS = ["multidegrees", "nnz_beta1", "sum_beta1", "max_beta1", "nnz_beta2", "sum_beta2", "max_beta2",
        "nnz_beta3", "sum_beta3", "max_beta3"]
TYPE = {4: "edge.edge", 5: "edge.triangle", 6: "triangle.triangle"}


def run(conns: list, N: int, shard: int = 0, K: int = 1, rows_max: int = 0) -> dict:
    """WHAT: one shard of the scan; RETURNS {"agg", "Q", "rows", "seconds"}."""
    pr = prepare(conns, N)
    firsts = np.arange(shard, pr["m"], K, dtype=np.int64)
    t0 = time.time()
    agg, Q, rows = scan(pr["C"], pr["sz"], pr["edge_idx"], pr["tri_codes"], pr["tri_ids"], N, firsts, rows_max)
    return {"agg": agg, "Q": Q, "rows": rows, "seconds": time.time() - t0}


MAX_COLS = [3, 6, 9]      # columns holding a maximum: merged by max, the others by sum


def merge(aggs: list) -> np.ndarray:
    """WHAT: the aggregate of several shards (sums, except the maximum columns)."""
    out = sum(aggs)
    for j in MAX_COLS:
        out[:, :, j] = np.max(np.stack([a[:, :, j] for a in aggs]), axis=0)
    return out


def summary(agg: np.ndarray, Q: np.ndarray) -> dict:
    """WHAT: flat features: quadratic counts by type, and per (slots, inputs) the columns of COLS."""
    out = {f"quadratic_{TYPE[d]}": int(Q[d]) for d in (4, 5, 6)}
    out["quadratic_total"] = int(Q[4] + Q[5] + Q[6])
    for d in (4, 5, 6):
        for s in range(2, 7):
            if agg[d, s, 0]:
                for j, name in enumerate(COLS):
                    out[f"betti_{d}slots_{s}inputs_{name}"] = int(agg[d, s, j])
    for i, nm in ((1, "beta1"), (2, "beta2"), (3, "beta3")):
        out[f"total_nnz_{nm}"] = int(agg[:, :, 1 + 3 * (i - 1)].sum())
        out[f"total_sum_{nm}"] = int(agg[:, :, 2 + 3 * (i - 1)].sum())
    out["total_multidegrees"] = int(agg[:, :, 0].sum())
    return out


# ================================================================ checks
def checks(log=print) -> list:
    """Known answers: Charbel's hand cases of 26 Oct (4-cycle: one relation, Betti numbers (1, 1); triangle: ideal 0);
    every two-sum multidegree against toric_summaries.betti_engine (the definition of K^b computed directly) on small
    complexes; shards add up to the unsharded scan; on periodic TFIM n=4 far at r*, the quadratic counts of 17 Nov
    (7 876 edge.edge, 88 613 edge.triangle, 81 361 triangle.triangle) and betti_engine on 20 000 multidegrees."""
    from collections import defaultdict
    import itertools
    from toric_summaries import betti_engine, quadratic_from_scratch
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok), "detail": str(detail)})
        log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    def per_b(conns, N):
        """every two-sum b: {key: {i: beta}} from the scan's rows, and from betti_engine."""
        r = run(conns, N, rows_max=10 ** 7)
        mine = defaultdict(dict)
        for a, c, i, beta in r["rows"]:
            key = tuple(sorted(conns[a] + conns[c]))
            mine[key][int(i)] = int(beta)
        _, lb = betti_engine([tuple(c) for c in conns])
        ref = {}
        for a, c in itertools.combinations_with_replacement(range(len(conns)), 2):
            key = tuple(sorted(conns[a] + conns[c]))
            if key in ref:
                continue
            bd = defaultdict(int)
            for v in key:
                bd[v] += 1
            ref[key] = {i: x for i, x in lb(dict(bd)).items() if i >= 1}
        return r, dict(mine), ref

    c4 = [(0, 1), (1, 2), (2, 3), (0, 3)]
    r, mine, ref = per_b(c4, 4)
    add("4-cycle: one multidegree with beta_1 = 1, nothing else; one quadratic relation",
        mine == {k: v for k, v in ref.items() if v} == {(0, 1, 2, 3): {1: 1}} and r["Q"].sum() == 1, mine)
    r, mine, ref = per_b([(0, 1), (1, 2), (0, 2)], 3)
    add("triangle (edges only): no relation, every beta 0", not mine and r["Q"].sum() == 0, mine)
    r, mine, ref = per_b([(0, 1), (1, 2), (0, 2), (0, 1, 2)], 3)
    add("filled triangle: 2T = three edges gives beta_1 = 1 at (2,2,2)", mine == {k: v for k, v in ref.items() if v}
        and mine.get((0, 0, 1, 1, 2, 2)) == {1: 1}, mine)
    rng = np.random.default_rng(1119)
    worst_bad, total_b = 0, 0
    for trial in range(30):
        N = int(rng.integers(6, 11))
        pts = rng.uniform(size=(N, 2))
        Dm = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        rad = rng.uniform(0.3, 0.7)
        edges = [(a, b) for a in range(N) for b in range(a + 1, N) if Dm[a, b] <= rad]
        es = set(edges)
        tris = [(a, b, c) for a, b, c in itertools.combinations(range(N), 3)
                if {(a, b), (a, c), (b, c)} <= es and rng.uniform() < 0.8]
        conns = edges + tris
        r, mine, ref = per_b(conns, N)
        refnz = {k: v for k, v in ref.items() if v}
        bad = [k for k in set(mine) | set(refnz) if mine.get(k) != refnz.get(k)]
        worst_bad += len(bad)
        total_b += len(ref)
        Qs = quadratic_from_scratch(conns)
        if any(r["Q"][d] != Qs[TYPE[d]] for d in (4, 5, 6)):
            worst_bad += 1
        parts = [run(conns, N, s, 3) for s in range(3)]
        if not (np.array_equal(merge([p["agg"] for p in parts]), r["agg"]) and np.array_equal(sum(p["Q"] for p in parts), r["Q"])):
            worst_bad += 1
    add(f"30 random complexes: every two-sum beta = betti_engine, quadratic counts = from scratch, 3 shards = whole "
        f"({total_b} multidegrees)", worst_bad == 0, f"{worst_bad} mismatches")

    # periodic TFIM n=4 far at r*: the counts of 17 Nov, and betti_engine on a sample
    sys.path.insert(0, str(HERE))
    import pipeline as P
    d = P.load_problem("spin-generator-2:TFIM-periodic:n=4:h:far")
    tr = np.flatnonzero(d["split"] == "TRAIN")
    st = P.encode(d, tr)
    c = P.content(d, tr, st)
    sc = P.content_scales(c["blochs"], c["V"])
    wir = [P.wiring_distance(d["paulis"][i], d["n"]) for i in tr]
    stree = P.intrinsic_cech(P.distance_matrix(c, wir, sc))
    l0 = P.layer0_at_radius(stree, P.radius_of(stree)[0])
    conns = sorted(l0["edges"]) + sorted(l0["triangles"])
    r = run(conns, len(tr), rows_max=10 ** 8)
    want = {4: 7876, 5: 88613, 6: 81361}
    add("periodic TFIM n=4 far at r*: quadratic counts = 17 Nov (7 876, 88 613, 81 361)",
        all(int(r["Q"][k]) == v for k, v in want.items()), {k: int(r["Q"][k]) for k in want})
    mine = defaultdict(dict)
    for a, cc, i, beta in r["rows"]:
        mine[tuple(sorted(conns[a] + conns[cc]))][int(i)] = int(beta)
    _, lb = betti_engine(conns)
    pairs = rng.integers(0, len(conns), size=(20000, 2))
    bad = 0
    for a, cc in pairs:
        key = tuple(sorted(conns[a] + conns[cc]))
        bd = defaultdict(int)
        for v in key:
            bd[v] += 1
        refb = {i: x for i, x in lb(dict(bd)).items() if i >= 1}
        bad += refb != mine.get(key, {})
    add(f"periodic TFIM n=4 far at r*: 20 000 random two-sum multidegrees = betti_engine ({r['seconds']:.1f} s for all "
        f"{int(r['agg'][:, :, 0].sum())} multidegrees)", bad == 0, f"{bad} mismatches")
    return res


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "checks":
        res = checks()
        print(f"toric_complete checks: {sum(r['pass'] for r in res)} / {len(res)} pass")
        return
    task = sys.argv[2]
    safe = task.replace(":", "_").replace(" ", "_").replace("/", "_")
    folder = OUT / safe
    folder.mkdir(parents=True, exist_ok=True)
    if cmd == "shard":
        s, K = int(sys.argv[3]), int(sys.argv[4])
        rows_max = 10 ** 7 if "--rows" in sys.argv else 0
        lay = np.load(HERE.parent / "results" / "dataset" / "layer0" / f"{safe}.npz", allow_pickle=True)
        conns = [tuple(int(v) for v in c if v >= 0) for c in lay["conns"]]
        r = run(conns, int(lay["N"]), s, K, rows_max)
        np.savez_compressed(folder / f"shard_{s}_of_{K}.npz", agg=r["agg"], Q=r["Q"], rows=r["rows"],
                            seconds=r["seconds"])
        print(f"{task} shard {s}/{K}: {int(r['agg'][:, :, 0].sum())} multidegrees, {r['seconds']:.1f} s")
    elif cmd == "combine":
        K = int(sys.argv[3])
        files = [folder / f"shard_{s}_of_{K}.npz" for s in range(K)]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            print(f"missing shards: {missing}")
            sys.exit(1)
        parts = [np.load(f) for f in files]
        agg = merge([p["agg"] for p in parts])
        Q = sum(p["Q"] for p in parts)
        import json
        (folder / "summary.json").write_text(json.dumps(summary(agg, Q), indent=1))
        print(f"{task}: combined {K} shards -> {folder / 'summary.json'}")


if __name__ == "__main__":
    main()
