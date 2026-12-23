"""join_count.py — homomorphism counts of small patterns (edges and triangles on <= 6 vertices) into a layer-0 relation,
without intermediate tables, Claude, 29 Nov 2026.

HOW: the generic join of Ngo, Porat, Re & Rudra (PODS 2012): bind the pattern's vertices one at a time; the candidates for
a vertex are the intersection of what its connections to already-bound vertices allow (an edge to a bound vertex: its
neighbours; a triangle with two bound vertices: the third vertices of that pair; a triangle with one bound vertex: the
vertices sharing some triangle with it). Once some vertices are bound, the unbound ones split into independent parts
(no connection joins them), each counted separately and multiplied; a part reduced to one vertex is counted, not
enumerated. The split depends only on the pattern, so the plan is built once per pattern; the counting runs in numba.
The relation is either layer 0's present connections or its missing ones (toric_missing.py chooses).
"""
from __future__ import annotations

import itertools

import numpy as np
from numba import njit


# ================================================================ the relation
class Relation:
    """WHAT: edges (pairs) and triangles (triples) of distinct inputs, in every order, with lookup structures."""

    def __init__(self, edges: np.ndarray, tris: np.ndarray, N: int):
        self.N = N
        E = np.zeros((N, N), dtype=np.bool_)
        if len(edges):
            E[edges[:, 0], edges[:, 1]] = True
            E[edges[:, 1], edges[:, 0]] = True
        self.E = E
        # adjacency CSR
        self.adj_ptr = np.zeros(N + 1, dtype=np.int64)
        self.adj_ptr[1:] = np.cumsum(E.sum(1))
        self.adj = np.nonzero(E)[1].astype(np.int32)
        # triangles: all 6 orders, sorted by (u, v, w); CSR over pair code u*N + v
        if len(tris):
            t = np.concatenate([tris[:, list(p)] for p in itertools.permutations(range(3))]).astype(np.int64)
            code = t[:, 0] * N + t[:, 1]
            order = np.lexsort((t[:, 2], code))
            t, code = t[order], code[order]
            self.tri_w = t[:, 2].astype(np.int32)
            self.tri_ptr = np.searchsorted(code, np.arange(N * N + 1)).astype(np.int64)
            TP = np.zeros((N, N), dtype=np.bool_)
            TP[t[:, 0], t[:, 1]] = True
        else:
            self.tri_w = np.zeros(0, dtype=np.int32)
            self.tri_ptr = np.zeros(N * N + 1, dtype=np.int64)
            TP = np.zeros((N, N), dtype=np.bool_)
        self.TP = TP
        self.tpn_ptr = np.zeros(N + 1, dtype=np.int64)
        self.tpn_ptr[1:] = np.cumsum(TP.sum(1))
        self.tpn = np.nonzero(TP)[1].astype(np.int32)


# ================================================================ plans
# constraint kinds for binding vertex v:  0 edge to bound u;  1 triangle with bound u, w (v third);  2 triangle with one
# bound u (the pair (u, v) must lie in some triangle)
def build_plan(k: int, conns: tuple) -> tuple:
    """WHAT: a static plan (flat arrays) for counting homs of a connected pattern.
    node: var, constraint list, children nodes (independent parts after binding var)."""
    nodes = []          # each: dict(var, cons=[(kind,a,b)], checks=[], children=[ids])

    def make(component_vars: frozenset, bound: frozenset) -> int:
        # choose the next variable: most constraining
        best = None
        for v in component_vars:
            score = [0, 0, 0]
            for c in conns:
                if v not in c:
                    continue
                others = [u for u in c if u != v]
                nb = sum(u in bound for u in others)
                if len(c) == 2 and nb == 1:
                    score[0] += 1
                elif len(c) == 3 and nb == 2:
                    score[0] += 2
                elif len(c) == 3 and nb == 1:
                    score[1] += 1
                score[2] += 1
            key = (score[0], score[1], score[2], -v)
            if best is None or key > best[0]:
                best = (key, v)
        v = best[1]
        cons = []
        for c in conns:
            if v not in c:
                continue
            others = [u for u in c if u != v]
            bo = [u for u in others if u in bound]
            if len(c) == 2 and len(bo) == 1:
                cons.append((0, bo[0], -1))
            elif len(c) == 3 and len(bo) == 2:
                cons.append((1, bo[0], bo[1]))
            elif len(c) == 3 and len(bo) == 1:
                cons.append((2, bo[0], -1))
        nb = bound | {v}
        rest = component_vars - {v}
        # independent parts of the rest: joined by a connection with >= 2 unbound vertices in rest
        parent = {u: u for u in rest}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for c in conns:
            un = [u for u in c if u in rest]
            for u in un[1:]:
                parent[find(u)] = find(un[0])
        groups = {}
        for u in rest:
            groups.setdefault(find(u), set()).add(u)
        idx = len(nodes)
        nodes.append({"var": v, "cons": cons, "children": []})
        for g in groups.values():
            nodes[idx]["children"].append(make(frozenset(g), nb))
        return idx

    allv = frozenset(v for c in conns for v in c)
    make(allv, frozenset())
    # flatten
    n = len(nodes)
    var = np.array([d["var"] for d in nodes], dtype=np.int64)
    cptr = np.zeros(n + 1, dtype=np.int64)
    cptr[1:] = np.cumsum([len(d["cons"]) for d in nodes])
    cons = np.array([c for d in nodes for c in d["cons"]], dtype=np.int64).reshape(-1, 3)
    hptr = np.zeros(n + 1, dtype=np.int64)
    hptr[1:] = np.cumsum([len(d["children"]) for d in nodes])
    ch = np.array([c for d in nodes for c in d["children"]], dtype=np.int64)
    return var, cptr, cons, hptr, ch


# ================================================================ counting (numba)
@njit(cache=True)
def _in_tri(u, w, v, N, tri_ptr, tri_w):
    s, e = tri_ptr[u * N + w], tri_ptr[u * N + w + 1]
    if s == e:
        return False
    i = np.searchsorted(tri_w[s:e], v)
    return i < e - s and tri_w[s + i] == v


@njit(cache=True)
def _count(node, assign, var, cptr, cons, hptr, ch, N, E, TP, adj_ptr, adj, tpn_ptr, tpn, tri_ptr, tri_w):
    v = var[node]
    c0, c1 = cptr[node], cptr[node + 1]
    # base candidate list: the shortest list among the constraints, else all inputs
    best_len = N + 1
    best_kind = -1
    best_s = 0
    best_e = 0
    for j in range(c0, c1):
        kind, a, b = cons[j, 0], cons[j, 1], cons[j, 2]
        if kind == 0:
            s, e = adj_ptr[assign[a]], adj_ptr[assign[a] + 1]
        elif kind == 1:
            code = assign[a] * N + assign[b]
            s, e = tri_ptr[code], tri_ptr[code + 1]
        else:
            s, e = tpn_ptr[assign[a]], tpn_ptr[assign[a] + 1]
        if e - s < best_len:
            best_len = e - s
            best_kind = kind
            best_s = s
            best_e = e
    total = 0
    nchild = hptr[node + 1] - hptr[node]
    n_iter = best_len if best_kind >= 0 else N
    for it in range(n_iter):
        if best_kind == 0:
            x = adj[best_s + it]
        elif best_kind == 1:
            x = tri_w[best_s + it]
        elif best_kind == 2:
            x = tpn[best_s + it]
        else:
            x = it
        ok = True
        for j in range(c0, c1):
            kind, a, b = cons[j, 0], cons[j, 1], cons[j, 2]
            if kind == 0:
                if not E[assign[a], x]:
                    ok = False
                    break
            elif kind == 1:
                if not _in_tri(assign[a], assign[b], x, N, tri_ptr, tri_w):
                    ok = False
                    break
            else:
                if not TP[assign[a], x]:
                    ok = False
                    break
        if not ok:
            continue
        if nchild == 0:
            total += 1
            continue
        assign[v] = x
        prod = 1
        for h in range(hptr[node], hptr[node + 1]):
            cnt = _count(ch[h], assign, var, cptr, cons, hptr, ch, N, E, TP, adj_ptr, adj, tpn_ptr, tpn, tri_ptr, tri_w)
            prod *= cnt
            if prod == 0:
                break
        total += prod
    return total


def hom(k: int, conns: tuple, R: Relation, plans: dict) -> int:
    """WHAT: homs of a connected pattern into R (vertices may coincide; degenerate images are not in R)."""
    if (k, conns) not in plans:
        plans[(k, conns)] = build_plan(k, conns)
    var, cptr, cons, hptr, ch = plans[(k, conns)]
    assign = np.full(k, -1, dtype=np.int64)
    return int(_count(0, assign, var, cptr, cons, hptr, ch, R.N, R.E, R.TP, R.adj_ptr, R.adj, R.tpn_ptr, R.tpn,
                      R.tri_ptr, R.tri_w))
