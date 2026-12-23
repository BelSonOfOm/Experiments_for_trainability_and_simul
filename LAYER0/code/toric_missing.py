"""toric_missing.py — F and X of layer 0 counted through its MISSING connections, Claude, 29 Nov 2026.

Same targets as toric_tn.py (F = number of footprints, X = sum of chi(Y_b) over 6-slot footprints), same polynomials g in
the presence indicators x_c, but written in the absence indicators y_c = 1 - x_c (inclusion-exclusion; Stanley, EC I, 2.1):
   1 - prod_c x_c over a factorisation  =  OR_c y_c  =  sum over nonempty V of (-1)^(|V|+1) prod_{c in V} y_c.
Closure (layer 0 is a Cech complex): a missing edge makes every triangle containing it missing, so y_e y_T = y_e for e in T.
Each target becomes  sum over y-monomials W of h(W) * inj_y(W), where inj_y(W) counts injective maps of the template's r
inputs into the N inputs sending every connection of W onto a missing connection. Inputs untouched by W are free and
contribute the falling factorial (N - t)(N - t - 1)...; the touched part is turned into homomorphism counts by Mobius
inversion over partitions (Lovasz 2012, Sec. 5.2.3), and each connected homomorphism count is computed sparsely, by
variable elimination over the lists of missing edges and missing triangles (joins and group-by sums, exact int64).
Run: python3 toric_missing.py plan | check DATA_DIR OUT_CSV [MAX_PROBLEMS] | restrict DATA_DIR NPRIME COUNT SEED
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

SHAPES = {4: [(1, 1, 1, 1), (2, 1, 1), (2, 2)],
          5: [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1)],
          6: [(1, 1, 1, 1, 1, 1), (2, 1, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2)]}


# ================================================================ connections on a template as bits
@lru_cache(maxsize=None)
def conn_list(r: int) -> tuple:
    return tuple(c for k in (2, 3) for c in itertools.combinations(range(r), k))


@lru_cache(maxsize=None)
def bit_of(r: int) -> dict:
    return {c: i for i, c in enumerate(conn_list(r))}


@lru_cache(maxsize=None)
def closure_masks(r: int) -> tuple:
    """WHAT: for each edge bit, the mask of the triangle bits containing that edge."""
    cl, b = conn_list(r), bit_of(r)
    out = []
    for c in cl:
        if len(c) == 2:
            m = 0
            for t in cl:
                if len(t) == 3 and set(c) <= set(t):
                    m |= 1 << b[t]
            out.append((1 << b[c], m))
    return tuple(out)


def canon_y(mask: int, r: int) -> int:
    for eb, tm in closure_masks(r):
        if mask & eb:
            mask &= ~tm
    return mask


def pmul(p: dict, q: dict, r: int) -> dict:
    out = {}
    for a, x in p.items():
        for b, y in q.items():
            m = canon_y(a | b, r)
            out[m] = out.get(m, 0) + x * y
    return {k: v for k, v in out.items() if v}


def OR_poly(conns: list, r: int) -> dict:
    """WHAT: OR_c y_c over the given connections (= 1 - prod x_c), expanded."""
    b = bit_of(r)
    bits = sorted({b[c] for c in conns})
    out = {}
    for k in range(1, len(bits) + 1):
        for V in itertools.combinations(bits, k):
            m = canon_y(sum(1 << i for i in V), r)
            out[m] = out.get(m, 0) + (-1) ** (k + 1)
    return {k: v for k, v in out.items() if v}


def factorisations(mult: tuple, sizes: tuple) -> list:
    r = len(mult)
    pools = [[c for c in conn_list(r) if len(c) == s] for s in sizes]
    out = set()
    for combo in itertools.product(*pools):
        cnt = [0] * r
        for c in combo:
            for v in c:
                cnt[v] += 1
        if tuple(cnt) == tuple(mult):
            out.add(tuple(sorted(combo)))
    return sorted(out)


def poly_F(ns: int, mult: tuple) -> dict:
    """WHAT: g_F = 1 - prod_f OR(f) in y."""
    r = len(mult)
    sizes = {4: (2, 2), 5: (2, 3), 6: (3, 3)}[ns]
    prod = {0: 1}
    for f in factorisations(mult, sizes):
        prod = pmul(prod, OR_poly(list(set(f)), r), r)
    out = {0: 1}
    for k, v in prod.items():
        out[k] = out.get(k, 0) - v
    return {k: v for k, v in out.items() if v}


def poly_chi(mult: tuple) -> dict:
    """WHAT: chi(Y) = sum over face candidates F of (-1)^(|F|-1) [1 - prod_{M contains F} OR(M)], in y."""
    r = len(mult)
    supports = [frozenset(M) for M in factorisations(mult, (2, 2, 2))]
    cands = set()
    for s in supports:
        s = sorted(s)
        for k in range(1, len(s) + 1):
            cands.update(itertools.combinations(s, k))
    out = {}
    for F in cands:
        prod = {0: 1}
        for s in supports:
            if set(F) <= s:
                prod = pmul(prod, OR_poly(list(s), r), r)
        sign = (-1) ** (len(F) - 1)
        out[0] = out.get(0, 0) + sign
        for k, v in prod.items():
            out[k] = out.get(k, 0) - sign * v
    return {k: v for k, v in out.items() if v}


# ================================================================ canonical forms of y-monomials (patterns on r inputs)
@lru_cache(maxsize=None)
def perm_tables(r: int) -> tuple:
    """WHAT: for every permutation of the r inputs, the image bit of every connection bit."""
    cl, b = conn_list(r), bit_of(r)
    tabs = []
    for p in itertools.permutations(range(r)):
        tabs.append(np.array([b[tuple(sorted(p[v] for v in c))] for c in cl], dtype=np.int64))
    return tuple(tabs)


def canon_masks(masks: np.ndarray, r: int) -> np.ndarray:
    """WHAT: minimum over all permutations of the permuted mask (vectorised)."""
    nb = len(conn_list(r))
    bits = ((masks[:, None] >> np.arange(nb)[None, :]) & 1).astype(np.int64)
    best = None
    for tab in perm_tables(r):
        m = (bits << tab[None, :]).sum(1)
        best = m if best is None else np.minimum(best, m)
    return best


@lru_cache(maxsize=None)
def build_plan() -> dict:
    """WHAT: per target, {(r, canonical y-mask): coefficient}, already divided... kept with |Aut| per shape:
    value = sum_shape (1/aut) sum_W coef_W * inj_y(W on r inputs)."""
    plan = {"F": [], "X": []}
    for ns, shapes in SHAPES.items():
        for mult in shapes:
            r = len(mult)
            aut = sum(1 for p in itertools.permutations(range(r)) if all(mult[p[i]] == mult[i] for i in range(r)))
            polys = {"F": poly_F(ns, mult)}
            if ns == 6:
                polys["X"] = pmul(polys["F"], poly_chi(mult), r)
            for name, poly in polys.items():
                ks = np.array(list(poly.keys()), dtype=np.int64)
                vs = np.array(list(poly.values()), dtype=object)
                cm = canon_masks(ks, r) if len(ks) else ks
                acc = {}
                for c, v in zip(cm.tolist(), vs):
                    acc[c] = acc.get(c, 0) + v
                acc = {k: v for k, v in acc.items() if v}
                plan[name].append((r, aut, acc))
    return plan


# ================================================================ counting on the data
class Present:
    """WHAT: the present edges and triangles of layer 0, as relation tables in every order (the sparse side)."""

    def __init__(self, conns: np.ndarray, N: int):
        self.N = N
        e = np.sort(conns[conns[:, 2] < 0][:, :2], axis=1)
        t = np.sort(conns[conns[:, 2] >= 0], axis=1)
        self.n_me, self.n_mt = len(e), len(t)
        import join_count as jc
        self.R = jc.Relation(e, t, N)


class Missing:
    """WHAT: the missing edges and missing triangles of layer 0 (pairs/triples of distinct inputs), as sorted tables."""

    def __init__(self, conns: np.ndarray, N: int):
        self.N = N
        e = np.sort(conns[conns[:, 2] < 0][:, :2], axis=1)
        t = np.sort(conns[conns[:, 2] >= 0], axis=1)
        present_e = np.zeros((N, N), dtype=bool)
        present_e[e[:, 0], e[:, 1]] = True
        iu = np.triu_indices(N, 1)
        miss = ~present_e[iu]
        me = np.stack([iu[0][miss], iu[1][miss]], 1)
        # missing triangles: all triples minus present ones (codes)
        code_p = np.sort((t[:, 0] * N + t[:, 1]) * N + t[:, 2])
        allt = np.array(list(itertools.combinations(range(N), 3)), dtype=np.int64) if N <= 400 else None
        if allt is None:
            raise ValueError("N too large for the direct triple list in this prototype")
        code_a = (allt[:, 0] * N + allt[:, 1]) * N + allt[:, 2]
        mt = allt[~np.isin(code_a, code_p, assume_unique=True)]
        # symmetric (all orderings) relation tables, so homomorphisms can map pattern vertices in any order
        self.n_me, self.n_mt = len(me), len(mt)
        import join_count as jc
        self.R = jc.Relation(me, mt, N)


def hom_connected(k: int, conns: tuple, M: Missing) -> int:
    """WHAT: number of maps of the pattern's k vertices into the inputs sending every connection onto a missing one
    (vertices may coincide; degenerate images are excluded by the tables). Variable elimination, greedy min-scope."""
    factors = []
    for c in conns:
        base = M.E if len(c) == 2 else M.T
        df = base.copy()
        df.columns = [f"v{v}" for v in c]
        df["w"] = np.int64(1)
        factors.append(df)
    vars_left = {f"v{v}" for c in conns for v in c}
    while vars_left:
        best = None
        for v in vars_left:
            fs = [f for f in factors if v in f.columns]
            scope = set().union(*[set(f.columns) - {"w"} for f in fs]) - {v}
            key = (len(scope), sum(len(f) for f in fs))
            if best is None or key < best[0]:
                best = (key, v, fs, scope)
        _, v, fs, scope = best
        j = fs[0]
        for f in fs[1:]:
            on = sorted((set(j.columns) & set(f.columns)) - {"w"})
            j = j.merge(f, on=on, suffixes=("", "_r")) if on else j.merge(f, how="cross", suffixes=("", "_r"))
            j["w"] = j["w"] * j["w_r"]
            j = j.drop(columns=["w_r"])
            if len(j) == 0:
                return 0
        scope = sorted(scope)
        if scope:
            j = j.groupby(scope, as_index=False, sort=False)["w"].sum()
        else:
            j = pd.DataFrame({"w": [j["w"].sum()]})
        factors = [f for f in factors if f not in fs] if False else [f for f in factors if not any(f is g for g in fs)]
        factors.append(j)
        vars_left.discard(v)
    tot = 1
    for f in factors:
        tot *= int(f["w"].sum())
    return tot


def set_partitions(items: list):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def components(k: int, conns: tuple) -> list:
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for c in conns:
        for v in c[1:]:
            parent[find(v)] = find(c[0])
    groups = {}
    for c in conns:
        groups.setdefault(find(c[0]), []).append(c)
    out = []
    for g in groups.values():
        vs = sorted({v for c in g for v in c})
        rel = {v: i for i, v in enumerate(vs)}
        out.append((len(vs), tuple(sorted(tuple(sorted(rel[v] for v in c)) for c in g))))
    return out


def canon_small(k: int, conns: tuple) -> tuple:
    best = None
    for p in itertools.permutations(range(k)):
        cs = tuple(sorted(tuple(sorted(p[v] for v in c)) for c in conns))
        if best is None or cs < best:
            best = cs
    return (k, best)


class Counter_:
    def __init__(self, M: Missing):
        self.M = M
        self.hom_cache = {}
        self.inj_cache = {}
        self.plans = {}

    def hom(self, k, conns):
        key = canon_small(k, conns)
        if key not in self.hom_cache:
            import join_count as jc, os
            t0 = time.time()
            if os.environ.get("TM_DEBUG"):
                print("  start hom", key, flush=True)
            self.hom_cache[key] = jc.hom(key[0], key[1], self.M.R, self.plans)
            if os.environ.get("TM_DEBUG") and time.time() - t0 > 1:
                print("  slow hom", key, self.hom_cache[key], "%.1fs" % (time.time() - t0), flush=True)
        return self.hom_cache[key]

    def inj_touched(self, k: int, conns: tuple) -> int:
        """WHAT: injective maps of the k touched vertices with every connection onto a missing one."""
        key = canon_small(k, conns)
        if key in self.inj_cache:
            return self.inj_cache[key]
        total = 0
        for part in set_partitions(list(range(k))):
            blk = {}
            for b, B in enumerate(part):
                for v in B:
                    blk[v] = b
            qc = []
            ok = True
            for c in conns:
                img = tuple(sorted(blk[v] for v in c))
                if len(set(img)) < len(img):
                    ok = False
                    break
                qc.append(img)
            if not ok:
                continue
            mu = 1
            for B in part:
                mu *= (-1) ** (len(B) - 1) * math.factorial(len(B) - 1)
            h = 1
            for (kk, cc) in components(len(part), tuple(sorted(set(qc)))):
                h *= self.hom(kk, cc)
                if h == 0:
                    break
            total += mu * h
        self.inj_cache[key] = total
        return total

    def inj(self, r: int, mask: int) -> int:
        cl = conn_list(r)
        conns = [cl[i] for i in range(len(cl)) if mask >> i & 1]
        touched = sorted({v for c in conns for v in c})
        t = len(touched)
        N = self.M.N
        free = 1
        for i in range(r - t):
            free *= (N - t - i)
        if not conns:
            return free
        rel = {v: i for i, v in enumerate(touched)}
        cc = tuple(sorted(tuple(sorted(rel[v] for v in c)) for c in conns))
        return self.inj_touched(t, cc) * free


def evaluate_present(conns: np.ndarray, N: int) -> dict:
    """WHAT: the same targets from the present side: the x-plan of toric_tn.py (homomorphism patterns with
    coefficients), each pattern counted sparsely on the present connections, components multiplied."""
    import toric_tn
    P = Present(conns, N)
    C = Counter_(P)
    res = {"F": 0, "X": 0}
    for (name, ns, mult), (aut, acc) in toric_tn.build_plan().items():
        s = 0
        for (k, cs), coef in acc.items():
            h = N ** (k - len({v for c in cs for v in c}))
            for kk, cc in components(k, cs):
                h *= C.hom(kk, cc)
                if h == 0:
                    break
            s += coef * h
        assert s % aut == 0
        res[name] += s // aut
    res["n_hom_patterns"] = len(C.hom_cache)
    return res


def evaluate(conns: np.ndarray, N: int) -> dict:
    """WHAT: the side with fewer connections: present when layer 0 is sparse, missing when it is dense."""
    m = len(conns)
    if m <= (math.comb(N, 2) + math.comb(N, 3)) // 2:
        r = evaluate_present(conns, N)
        r["side"] = "present"
        return r
    r = evaluate_missing(conns, N)
    r["side"] = "missing"
    return r


def evaluate_missing(conns: np.ndarray, N: int) -> dict:
    M = Missing(conns, N)
    C = Counter_(M)
    plan = build_plan()
    res = {}
    for name, parts in plan.items():
        tot = 0
        for (r, aut, acc) in parts:
            s = 0
            for mask, coef in acc.items():
                s += coef * C.inj(r, mask)
            assert s % aut == 0, (name, r, aut)
            tot += s // aut
        res[name] = tot
    res["n_missing_edges"], res["n_missing_triangles"] = M.n_me, M.n_mt
    res["n_hom_patterns"] = len(C.hom_cache)
    return res


def main():
    if sys.argv[1] == "plan":
        t0 = time.time()
        plan = build_plan()
        for name, parts in plan.items():
            for (r, aut, acc) in parts:
                print(name, r, aut, "y-patterns", len(acc))
        print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
