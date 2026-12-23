"""toric_tn.py — the toric readings of layer 0 (two-connection degrees) by tensor-network contraction, Claude, 28 Nov 2026.

WHAT IT COMPUTES, exactly, without enumerating pairs of connections:
  F  = number of distinct footprints b (sums of two connections),
  X  = sum over 6-slot footprints of chi(Y_b) (Y_b: complex of the three-edge factorisations, toric_patterns_check.py D),
from which, with P = m(m+1)/2:   Q = P - F,  delta_2 = Q/P,  -S1+S2-S3 = -Q - X,  kappa_2 = (-Q - X)/F.

HOW (each step with its source):
  1. A footprint b is an injective map phi from a template (inputs with multiplicities, a "shape") to the N inputs, up to
     the automorphisms Aut of the shape. Whether b is a footprint, and chi(Y_b), are polynomials in the presence
     indicators x_c of the connections c on the template: g_F = 1 - prod_f (1 - m_f) over the two-connection
     factorisations f of the shape (m_f the product of its connections), and g_X = g_F * chi(Y), with chi(Y) the
     Euler characteristic written through the faces (toric_patterns_check.py). Expanding gives sum_U ghat(U) prod_{c in U} x_c.
  2. Summing prod_{c in U} x_c over injective phi is the number of injective homomorphisms of the pattern U into layer 0;
     by Mobius inversion over the partitions of the template's vertices it is a signed sum of homomorphism counts
     (Lovasz, Large Networks and Graph Limits, 2012, Sec. 5.2.3; Curticapean, Dell & Marx, STOC 2017, Sec. 3).
  3. A homomorphism count is the contraction of a tensor network built from the adjacency matrix A and the triangle
     tensor T of layer 0. Its cost is set by the contraction order (TNCO: Pfeifer et al. 2014; Gray & Kourtis, Quantum 5,
     410, 2021, cotengra). The networks depend only on the shapes, not on the problem: their orders are found once.
Run:  python3 toric_tn.py check DATA_DIR MAX_N OUT_CSV      (compare with the complete scans)
      python3 toric_tn.py cost N1 N2 ...                     (FLOPs of every network at these N)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

# ================================================================ shapes and factorisations
SHAPES = {4: [(1, 1, 1, 1), (2, 1, 1), (2, 2)],
          5: [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1)],
          6: [(1, 1, 1, 1, 1, 1), (2, 1, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2)]}


def connections_on(r: int) -> list:
    """WHAT: every possible connection (edge or triangle) on template vertices 0..r-1, as sorted tuples."""
    return [c for k in (2, 3) for c in itertools.combinations(range(r), k)]


def factorisations(mult: tuple, sizes: tuple) -> list:
    """WHAT: multisets of connections with the given sizes whose slot counts equal mult (each as a tuple of connections)."""
    r = len(mult)
    pools = [[c for c in connections_on(r) if len(c) == s] for s in sizes]
    out = set()
    for combo in itertools.product(*pools):
        cnt = [0] * r
        for c in combo:
            for v in c:
                cnt[v] += 1
        if tuple(cnt) == tuple(mult):
            out.add(tuple(sorted(combo)))
    return sorted(out)


def automorphisms(mult: tuple) -> list:
    r = len(mult)
    return [p for p in itertools.permutations(range(r)) if all(mult[p[i]] == mult[i] for i in range(r))]


# ================================================================ polynomials in presence indicators
# a monomial is a frozenset of connections; x_c^2 = x_c; closure: an edge inside a triangle of the monomial is dropped
# (layer 0 is a Cech complex, so a present triangle has its three edges present; checked on the data by `closure_ok`)
def canon(mono) -> frozenset:
    tris = [c for c in mono if len(c) == 3]
    keep = set(mono)
    for t in tris:
        for e in itertools.combinations(t, 2):
            keep.discard(e)
    return frozenset(keep)


def pmul(p: dict, q: dict) -> dict:
    out = {}
    for a, x in p.items():
        for b, y in q.items():
            m = canon(a | b)
            out[m] = out.get(m, 0) + x * y
    return {k: v for k, v in out.items() if v}


def one_minus_prod(monos: list) -> dict:
    """WHAT: 1 - prod (1 - m) over the given monomials, expanded."""
    p = {frozenset(): 1}
    for m in monos:
        p = pmul(p, {frozenset(): 1, canon(frozenset(m)): -1})
    p[frozenset()] = p.get(frozenset(), 0) - 1
    return {k: -v for k, v in p.items() if v}


def chi_Y_poly(mult: tuple) -> dict:
    """WHAT: chi(Y) as a polynomial: sum over nonempty face candidates F (sets of distinct edges inside the support of some
    three-edge factorisation) of (-1)^(|F|-1) * [F is a face], with [F is a face] = 1 - prod_{M: F in supp M} (1 - x_M)."""
    f3 = factorisations(mult, (2, 2, 2))
    supports = [frozenset(M) for M in f3]
    cands = set()
    for s in supports:
        s = sorted(s)
        for k in range(1, len(s) + 1):
            cands.update(itertools.combinations(s, k))
    out = {}
    for F in cands:
        Ms = [s for s in supports if set(F) <= s]
        ind = one_minus_prod([tuple(s) for s in Ms])
        sign = (-1) ** (len(F) - 1)
        for k, v in ind.items():
            out[k] = out.get(k, 0) + sign * v
    return {k: v for k, v in out.items() if v}


def target_polys(nslots: int, mult: tuple) -> dict:
    """WHAT: {'F': g_F, 'X': g_X} for one shape."""
    sizes = {4: (2, 2), 5: (2, 3), 6: (3, 3)}[nslots]
    f2 = factorisations(mult, sizes)
    gF = one_minus_prod([tuple(set(f)) for f in f2])
    out = {"F": gF}
    if nslots == 6:
        out["X"] = pmul(gF, chi_Y_poly(mult))
    return out


# ================================================================ injective homomorphisms -> homomorphisms
def set_partitions(items: list):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def quotient_terms(mono: frozenset, r: int) -> list:
    """WHAT: [(mu, pattern)] with inj(mono) = sum mu * hom(pattern); pattern = (k, tuple of connections on 0..k-1).
    Partitions that merge two vertices of one connection give hom = 0 and are skipped."""
    out = []
    for part in set_partitions(list(range(r))):
        blk = {}
        for b, B in enumerate(part):
            for v in B:
                blk[v] = b
        ok = True
        conns = []
        for c in mono:
            img = tuple(sorted(blk[v] for v in c))
            if len(set(img)) < len(img):
                ok = False
                break
            conns.append(img)
        if not ok:
            continue
        mu = 1
        for B in part:
            mu *= (-1) ** (len(B) - 1) * math.factorial(len(B) - 1)
        out.append((mu, (len(part), tuple(sorted(set(conns))))))
    return out


def canon_pattern(k: int, conns: tuple) -> tuple:
    """WHAT: a canonical form of a pattern up to relabelling its vertices (minimum over permutations)."""
    best = None
    for p in itertools.permutations(range(k)):
        cs = tuple(sorted(tuple(sorted(p[v] for v in c)) for c in conns))
        if best is None or cs < best:
            best = cs
    return (k, best)


@lru_cache(maxsize=None)
def build_plan() -> dict:
    """WHAT: for every target ('F' by slot class, 'X'), the integer coefficients of hom counts of canonical patterns:
    value = sum over patterns of coef * hom(pattern) / |Aut| per shape (kept as Fractions-free integers per shape)."""
    plan = {}
    for ns, shapes in SHAPES.items():
        for mult in shapes:
            r = len(mult)
            aut = len(automorphisms(mult))
            for name, poly in target_polys(ns, mult).items():
                acc = {}
                for mono, coef in poly.items():
                    for mu, (k, conns) in quotient_terms(mono, r):
                        key = canon_pattern(k, conns)
                        acc[key] = acc.get(key, 0) + coef * mu
                acc = {k: v for k, v in acc.items() if v}
                plan[(name, ns, mult)] = (aut, acc)
    return plan


# ================================================================ contraction
LETTERS = "abcdefghij"


def pattern_eq(k: int, conns: tuple) -> tuple:
    terms, ops = [], []
    for c in conns:
        terms.append("".join(LETTERS[v] for v in c))
        ops.append("A" if len(c) == 2 else "T")
    used = set("".join(terms))
    free = [LETTERS[v] for v in range(k) if LETTERS[v] not in used]   # isolated vertices: factor N each
    return ",".join(terms) + "->", ops, len(free)


def hom(k: int, conns: tuple, A: np.ndarray, T: np.ndarray) -> int:
    N = A.shape[0]
    if not conns:
        return N ** k
    eq, ops, nfree = pattern_eq(k, conns)
    arrs = [A if o == "A" else T for o in ops]
    val = np.einsum(eq, *arrs, optimize="optimal" if len(arrs) <= 6 else "greedy")
    return int(round(float(val))) * N ** nfree


def evaluate(A: np.ndarray, T: np.ndarray) -> dict:
    plan = build_plan()
    cache = {}
    res = {"F": 0, "X": 0}
    for (name, ns, mult), (aut, acc) in plan.items():
        tot = 0
        for (k, conns), coef in acc.items():
            if (k, conns) not in cache:
                cache[(k, conns)] = hom(k, conns, A, T)
            tot += coef * cache[(k, conns)]
        assert tot % aut == 0, (name, ns, mult, tot, aut)
        res[name] += tot // aut
        res[(name, ns)] = res.get((name, ns), 0) + tot // aut
    res["n_patterns"] = len(cache)
    return res


def tensors(conns: np.ndarray, N: int) -> tuple:
    A = np.zeros((N, N))
    T = np.zeros((N, N, N))
    e = conns[conns[:, 2] < 0]
    A[e[:, 0], e[:, 1]] = 1
    A[e[:, 1], e[:, 0]] = 1
    t = np.sort(conns[conns[:, 2] >= 0], axis=1)
    for p in itertools.permutations(range(3)):
        T[t[:, p[0]], t[:, p[1]], t[:, p[2]]] = 1
    return A, T


def closure_ok(A: np.ndarray, T: np.ndarray) -> bool:
    u, v, w = np.nonzero(T)
    return bool(np.all(A[u, v] == 1) and np.all(A[u, w] == 1) and np.all(A[v, w] == 1))


def main() -> None:
    if sys.argv[1] == "plan":
        plan = build_plan()
        pats = set()
        for (name, ns, mult), (aut, acc) in plan.items():
            print(name, ns, mult, "aut", aut, "patterns", len(acc))
            pats |= set(acc)
        print("distinct patterns", len(pats))
        return
    if sys.argv[1] == "check":
        import csv
        data, maxN = Path(sys.argv[2]), int(sys.argv[3])
        ref = {r["task"]: r for r in csv.DictReader(open(sys.argv[5] if len(sys.argv) > 5 else "check159.csv"))}
        rows = []
        for jf in sorted((data / "rows").glob("*.json")):
            z = np.load(data / "layer0" / (jf.stem + ".npz"))
            N = int(z["N"])
            if N > maxN:
                continue
            conns = np.asarray(z["conns"], dtype=np.int64)
            m = len(conns)
            A, T = tensors(conns, N)
            t0 = time.time()
            r = evaluate(A, T)
            P = m * (m + 1) // 2
            Q = P - r["F"]
            signed = -Q - r["X"]
            R = ref[jf.stem]
            ok_F = r["F"] == int(R["F"])
            ok_s = signed == int(R["signed_stored"])
            ok_q = (r[("F", 4)], r[("F", 5)], r[("F", 6)])
            rows.append({"task": jf.stem, "N": N, "m": m, "closure": closure_ok(A, T), "F_ok": ok_F,
                         "signed_ok": ok_s, "sec": round(time.time() - t0, 2)})
            print(rows[-1], flush=True)
        with open(sys.argv[4], "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("F ok", sum(r["F_ok"] for r in rows), "/", len(rows), " signed ok", sum(r["signed_ok"] for r in rows),
              " closure", sum(r["closure"] for r in rows))


if __name__ == "__main__":
    main()
