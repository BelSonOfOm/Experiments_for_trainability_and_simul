"""persistence_large.py — the barcode of layer 0's intrinsic Čech filtration for large training sets, without gudhi.

WHY (19 Nov 2026, LOG.md): the eight COVARIANCE problems have up to 3 447 training inputs; gudhi would hold about
6.8 x 10^9 triangles (about 3 TB at the 450 bytes per simplex measured with gudhi). This file computes the same barcode
in dimensions 0 and 1, and layer 0 at any radius, holding only the edge and triangle values (8 bytes each: about 55 GB
at N = 3 447, one large-memory node).
WHAT, with the filtration of layer0_build.intrinsic_cech (vertices at 0; edge {a, b} at min_w max(D[w,a], D[w,b]);
triangle {a, b, c} at min_w max(D[w,a], D[w,b], D[w,c]); w over all training inputs):
  1. values   every edge and triangle value, stored in colex order (edge {a<b}: b(b-1)/2 + a; triangle {a<b<c}:
              C(c,3) + C(b,2) + a, the combinatorial number system used by Ripser, Bauer 2021);
  2. order    a total order on edges and on triangles: by value, ties by index; faces never come after their cofaces,
              since a triangle's value is at least each of its edges' values;
  3. dim 0    Kruskal's algorithm on the ordered edges (union-find): each merging edge closes a bar [0, value) of
              dimension 0 (single linkage, Carlsson & Mémoli 2010); one bar [0, inf);
  4. dim 1    persistent cohomology over F2 (de Silva, Morozov & Vejdemo-Johansson 2011), the edges taken from last to
              first, each column being the coboundary of an edge (its triangles), its pivot the earliest triangle;
              edges that merged components are skipped ("clearing", Chen & Kerber 2011; Bauer 2021); an edge whose
              earliest triangle has it as its latest edge is an apparent pair, settled without reduction (Bauer 2021,
              Sec. 3.5); the other columns are reduced by adding the coboundaries of earlier-reduced columns, kept as a
              heap with cancellation. A pair (edge e, triangle t) is a bar [value(e), value(t)) of dimension 1.
     Bars of length 0 are left out, as gudhi does (min_persistence = 0 keeps only positive lengths).
CHECK (python3 persistence_large.py checks): the barcode equals gudhi's (layer0_build.intrinsic_cech) on random metric
spaces and on real problems, r* by option A is the same, and layer 0 at r* is the same set of edges and triangles.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from numba import njit, prange


# ================================================================ values
@njit(parallel=True)
def edge_values(D):
    N = D.shape[0]
    E = np.empty(N * (N - 1) // 2)
    for b in prange(1, N):
        base = b * (b - 1) // 2
        for a in range(b):
            m = np.inf
            for w in range(N):
                x = D[w, a] if D[w, a] > D[w, b] else D[w, b]
                if x < m:
                    m = x
            E[base + a] = m
    return E


@njit
def _c3(c):
    return c * (c - 1) * (c - 2) // 6


@njit(parallel=True)
def triangle_values(D):
    N = D.shape[0]
    T = np.empty(N * (N - 1) * (N - 2) // 6)
    for c in prange(2, N):
        Mbc = np.empty(N)
        for b in range(1, c):
            for w in range(N):
                Mbc[w] = D[w, b] if D[w, b] > D[w, c] else D[w, c]
            base = _c3(c) + b * (b - 1) // 2
            for a in range(b):
                m = np.inf
                for w in range(N):
                    x = D[w, a] if D[w, a] > Mbc[w] else Mbc[w]
                    if x < m:
                        m = x
                T[base + a] = m
    return T


@njit
def tri_index(a, b, c):
    # a < b < c
    return _c3(c) + b * (b - 1) // 2 + a


@njit
def edge_index(a, b):
    if a > b:
        a, b = b, a
    return b * (b - 1) // 2 + a


@njit
def _sort3(x, y, z):
    if x > y:
        x, y = y, x
    if y > z:
        y, z = z, y
    if x > y:
        x, y = y, x
    return x, y, z


@njit
def _less(v1, i1, v2, i2):
    return v1 < v2 or (v1 == v2 and i1 < i2)


# ================================================================ dimension 0
@njit
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit
def kruskal(E, order, N):
    """RETURNS the merging edges (in order) and their values."""
    parent = np.arange(N)
    merged = np.zeros(E.shape[0], dtype=np.bool_)
    deaths = np.empty(N - 1)
    nd = 0
    # vertices of each edge index from the colex code
    for j in range(order.shape[0]):
        e = order[j]
        b = int((1 + math.sqrt(1 + 8 * e)) // 2)
        while b * (b - 1) // 2 > e:
            b -= 1
        while (b + 1) * b // 2 <= e:
            b += 1
        a = e - b * (b - 1) // 2
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[ra] = rb
            merged[e] = True
            deaths[nd] = E[e]
            nd += 1
            if nd == N - 1:
                break
    return merged, deaths[:nd]


# ================================================================ dimension 1
@njit
def _edge_vertices(e):
    b = int((1 + math.sqrt(1 + 8 * e)) // 2)
    while b * (b - 1) // 2 > e:
        b -= 1
    while (b + 1) * b // 2 <= e:
        b += 1
    return e - b * (b - 1) // 2, b


@njit(parallel=True)
def earliest_cofacets(E, T, N, todo):
    """For each edge in todo: its earliest triangle (by value, then index), and whether the pair is apparent (the
    edge is that triangle's latest edge by value, then index)."""
    tmin = np.empty(todo.shape[0], dtype=np.int64)
    apparent = np.zeros(todo.shape[0], dtype=np.bool_)
    for j in prange(todo.shape[0]):
        e = todo[j]
        a, b = _edge_vertices(e)
        bv, bi = np.inf, -1
        for w in range(N):
            if w == a or w == b:
                continue
            x, y, z = _sort3(a, b, w)
            t = tri_index(x, y, z)
            if _less(T[t], t, bv, bi):
                bv, bi = T[t], t
        tmin[j] = bi
        x, y, z = _sort3(a, b, _third(bi, a, b, N))
        # latest edge of the triangle
        e1, e2, e3 = edge_index(x, y), edge_index(x, z), edge_index(y, z)
        lv, li = E[e1], e1
        if _less(lv, li, E[e2], e2):
            lv, li = E[e2], e2
        if _less(lv, li, E[e3], e3):
            lv, li = E[e3], e3
        apparent[j] = li == e
    return tmin, apparent


@njit
def _tri_vertices(t, N):
    c = 2
    while _c3(c + 1) <= t:
        c += 1
    r = t - _c3(c)
    b = 1
    while (b + 1) * b // 2 <= r:
        b += 1
    a = r - b * (b - 1) // 2
    return a, b, c


@njit
def _third(t, a, b, N):
    x, y, z = _tri_vertices(t, N)
    if x != a and x != b:
        return x
    if y != a and y != b:
        return y
    return z


# a binary heap of (value, index) pairs held in two growing arrays
@njit
def _push(hv, hi, size, v, i):
    if size >= hv.shape[0]:
        nv = np.empty(2 * hv.shape[0])
        ni = np.empty(2 * hv.shape[0], dtype=np.int64)
        nv[:size] = hv[:size]
        ni[:size] = hi[:size]
        hv, hi = nv, ni
    k = size
    hv[k], hi[k] = v, i
    while k > 0:
        p = (k - 1) // 2
        if _less(hv[k], hi[k], hv[p], hi[p]):
            hv[k], hv[p] = hv[p], hv[k]
            hi[k], hi[p] = hi[p], hi[k]
            k = p
        else:
            break
    return hv, hi, size + 1


@njit
def _pop(hv, hi, size):
    v, i = hv[0], hi[0]
    size -= 1
    hv[0], hi[0] = hv[size], hi[size]
    k = 0
    while True:
        l, r, m = 2 * k + 1, 2 * k + 2, k
        if l < size and _less(hv[l], hi[l], hv[m], hi[m]):
            m = l
        if r < size and _less(hv[r], hi[r], hv[m], hi[m]):
            m = r
        if m == k:
            break
        hv[k], hv[m] = hv[m], hv[k]
        hi[k], hi[m] = hi[m], hi[k]
        k = m
    return v, i, size


@njit
def _push_coboundary(hv, hi, size, e, T, N):
    a, b = _edge_vertices(e)
    for w in range(N):
        if w == a or w == b:
            continue
        x, y, z = _sort3(a, b, w)
        t = tri_index(x, y, z)
        hv, hi, size = _push(hv, hi, size, T[t], t)
    return hv, hi, size


@njit
def _pivot(hv, hi, size):
    """the earliest triangle of the column after cancelling pairs (F2); -1 if the column is zero."""
    while size > 0:
        v, i, size = _pop(hv, hi, size)
        if size > 0 and hv[0] == v and hi[0] == i:
            _, _, size = _pop(hv, hi, size)
            continue
        hv, hi, size = _push(hv, hi, size, v, i)
        return i, hv, hi, size
    return -1, hv, hi, size


@njit
def reduce_dim1(E, T, N, cols, tmin, apparent):
    """cols: the edges to reduce, from last to first in the filtration order. RETURNS (pairs (edge, triangle),
    essential edges, number of columns reduced by additions)."""
    nT = T.shape[0]
    pivot_col = {}                       # triangle -> column id
    vstart = np.empty(cols.shape[0], dtype=np.int64)
    vlen = np.empty(cols.shape[0], dtype=np.int64)
    vbuf = np.empty(cols.shape[0] + 16, dtype=np.int64)
    vused = 0
    pairs = np.empty((cols.shape[0], 2), dtype=np.int64)
    npairs = 0
    essential = np.empty(cols.shape[0], dtype=np.int64)
    ness = 0
    reduced_by_addition = 0
    hv = np.empty(1024)
    hi = np.empty(1024, dtype=np.int64)
    work = np.empty(64, dtype=np.int64)
    for j in range(cols.shape[0]):
        e = cols[j]
        if apparent[j] and tmin[j] not in pivot_col:
            pivot_col[tmin[j]] = j
            if vused + 1 > vbuf.shape[0]:
                nb = np.empty(2 * vbuf.shape[0], dtype=np.int64)
                nb[:vused] = vbuf[:vused]
                vbuf = nb
            vstart[j], vlen[j] = vused, 1
            vbuf[vused] = e
            vused += 1
            pairs[npairs, 0], pairs[npairs, 1] = e, tmin[j]
            npairs += 1
            continue
        # full reduction: V(e) starts as {e}
        size = 0
        hv, hi, size = _push_coboundary(hv, hi, size, e, T, N)
        nwork = 1
        work[0] = e
        added = False
        while True:
            t, hv, hi, size = _pivot(hv, hi, size)
            if t < 0:
                essential[ness] = e
                ness += 1
                vstart[j], vlen[j] = vused, 0
                break
            if t in pivot_col:
                k = pivot_col[t]
                added = True
                for q in range(vlen[k]):
                    ed = vbuf[vstart[k] + q]
                    hv, hi, size = _push_coboundary(hv, hi, size, ed, T, N)
                    # V(e) ^= V(k)
                    found = -1
                    for r in range(nwork):
                        if work[r] == ed:
                            found = r
                            break
                    if found >= 0:
                        work[found] = work[nwork - 1]
                        nwork -= 1
                    else:
                        if nwork >= work.shape[0]:
                            nw = np.empty(2 * work.shape[0], dtype=np.int64)
                            nw[:nwork] = work[:nwork]
                            work = nw
                        work[nwork] = ed
                        nwork += 1
            else:
                pivot_col[t] = j
                if vused + nwork > vbuf.shape[0]:
                    nb = np.empty(2 * (vbuf.shape[0] + nwork), dtype=np.int64)
                    nb[:vused] = vbuf[:vused]
                    vbuf = nb
                vstart[j], vlen[j] = vused, nwork
                vbuf[vused:vused + nwork] = work[:nwork]
                vused += nwork
                pairs[npairs, 0], pairs[npairs, 1] = e, t
                npairs += 1
                break
        if added:
            reduced_by_addition += 1
    return pairs[:npairs], essential[:ness], reduced_by_addition


# ================================================================ the barcode and layer 0
def barcode(D: np.ndarray, log=None) -> dict:
    """WHAT: the bars of dimensions 0 and 1 (positive length), the edge and triangle values, timings."""
    N = len(D)
    D = np.ascontiguousarray(D, dtype=np.float64)
    t0 = time.time()
    E = edge_values(D)
    t1 = time.time()
    T = triangle_values(D)
    t2 = time.time()
    order = np.lexsort((np.arange(E.shape[0]), E))          # by value, then index
    merged, deaths0 = kruskal(E, order, N)
    iv0 = [(0.0, float(x)) for x in deaths0 if x > 0] + [(0.0, math.inf)]
    cols = order[::-1][~merged[order[::-1]]].astype(np.int64)  # non-merging edges, last to first
    tmin, apparent = earliest_cofacets(E, T, N, cols)
    t3 = time.time()
    pairs, essential, nred = reduce_dim1(E, T, N, cols, tmin, apparent)
    t4 = time.time()
    iv1 = [(float(E[e]), float(T[t])) for e, t in pairs if T[t] > E[e]]
    iv1 += [(float(E[e]), math.inf) for e in essential]
    out = {"iv0": np.array(iv0), "iv1": np.array(iv1).reshape(-1, 2), "E": E, "T": T,
           "seconds": {"edges": t1 - t0, "triangles": t2 - t1, "kruskal_and_apparent": t3 - t2, "reduction": t4 - t3},
           "columns": int(cols.shape[0]), "apparent": int(apparent.sum()), "reduced_by_addition": int(nred)}
    if log:
        log(f"N={N}: {out['seconds']}, {out['columns']} columns, {out['apparent']} apparent, {nred} reduced by addition")
    return out


@njit
def _count_le(T, r):
    c = 0
    for t in range(T.shape[0]):
        if T[t] <= r:
            c += 1
    return c


@njit
def _collect_le(T, r, out):
    c = 0
    for t in range(T.shape[0]):
        if T[t] <= r:
            out[c] = t
            c += 1
    return out


def layer0(E: np.ndarray, T: np.ndarray, N: int, r: float) -> dict:
    """WHAT: as connectome_build.layer0_at_radius: edges and triangles with value <= r (+1e-12), with their values."""
    rr = r + 1e-12
    edges = {}
    for e in np.flatnonzero(E <= rr):
        a, b = _edge_vertices(int(e))
        edges[(int(a), int(b))] = float(E[e])
    idx = _collect_le(T, rr, np.empty(_count_le(T, rr), dtype=np.int64))
    tris = {}
    for t in idx:
        a, b, c = _tri_vertices(int(t), N)
        tris[(int(a), int(b), int(c))] = float(T[t])
    return {"edges": edges, "triangles": tris}


# ================================================================ checks
def checks() -> list:
    sys.path.insert(0, ".")
    from layer0_build import intrinsic_cech
    import pipeline as P
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok)})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    def same(a, b):
        a = np.array(sorted(map(tuple, np.asarray(a).reshape(-1, 2))))
        b = np.array(sorted(map(tuple, np.asarray(b).reshape(-1, 2))))
        return a.shape == b.shape and (a.size == 0 or np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=False))

    rng = np.random.default_rng(1119)
    bad = 0
    for trial in range(40):
        N = int(rng.integers(5, 40))
        dim = int(rng.integers(1, 4))
        X = rng.normal(size=(N, dim))
        D = np.linalg.norm(X[:, None] - X[None], axis=-1)
        if trial % 4 == 3:
            D = np.round(D, 1)                               # many ties
        st = intrinsic_cech(D)
        bc = barcode(D)
        ok0 = same(st.persistence_intervals_in_dimension(0), bc["iv0"])
        ok1 = same(st.persistence_intervals_in_dimension(1), bc["iv1"])
        bad += (not ok0) + (not ok1)
    add("40 random metric spaces (5 to 40 points, a quarter with many ties): bars of dimensions 0 and 1 = gudhi",
        bad == 0, f"{bad} mismatches")
    for pid in ["spin-generator-2:TFIM-periodic:n=4:h:far", "sat-generator-2:3-SAT:n=6:satisfiable",
                "TU-molecules:ZINC_full:n=12:property0", "spin-generator-2:J1J2-open:n=12:dimerisation:near"]:
        d = P.load_problem(pid)
        tr = np.flatnonzero(d["split"] == "TRAIN")
        st_ = P.encode(d, tr)
        c = P.content(d, tr, st_)
        sc = P.content_scales(c["blochs"], c["V"])
        wir = [P.wiring_distance(d["paulis"][i], d["n"]) for i in tr]
        D = P.distance_matrix(c, wir, sc)
        st = P.intrinsic_cech(D)
        bc = barcode(D)
        ok = same(st.persistence_intervals_in_dimension(0), bc["iv0"]) and \
            same(st.persistence_intervals_in_dimension(1), bc["iv1"])
        r1 = P.radius_of(st)[0]
        r2 = P.optimal_radius(bc["iv0"], bc["iv1"])[0]
        l1 = P.layer0_at_radius(st, r1)
        l2 = layer0(bc["E"], bc["T"], len(D), r2)
        ok_l0 = set(l1["edges"]) == set(l2["edges"]) and set(l1["triangles"]) == set(l2["triangles"])
        add(f"{pid}: barcode = gudhi, r* (A) = {r2:.6f}, layer 0 at r* = gudhi's ({len(l2['edges'])} edges, "
            f"{len(l2['triangles'])} triangles); {bc['apparent']}/{bc['columns']} apparent, {bc['seconds']}",
            ok and abs(r1 - r2) < 1e-15 and ok_l0)
    print(f"persistence_large checks: {sum(r['pass'] for r in res)} / {len(res)} pass")
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["checks"]:
        checks()
