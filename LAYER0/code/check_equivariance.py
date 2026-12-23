"""check_equivariance.py — are the phase-1 circuits structure-preserving in the sense of the equivariant-QNN literature?

WHAT IT CHECKS (literature: Larocca et al., PRX Quantum 3, 030341, 2022; Meyer et al., PRX Quantum 4, 010328, 2023;
Nguyen et al., PRX Quantum 5, 020328, 2024). A circuit preserves the structure of a task when every generator commutes with
R(g) for every g in the task's symmetry group G (the transformations of the input that leave the label unchanged), and the
encoding is equivariant. Here G acts by permuting qubits (and, for SAT, also by negating variables, R = X_j).

  G_label per type, from the label rule stored in harvest.sqlite:
    GRAPH       the label is a graph invariant (spectral radius, clustering, lambda2, matching, bipartite, ...): all
                relabellings of the vertices, G = S_n.
    DIAGONAL    satisfiable / planted are unchanged by renaming variables and by negating a variable in every clause:
                G = S_n (renaming) and Z_2^n (negations); reported separately.
    QUANTUM     a phase label of a chain: the chain's own symmetries, reflection (open), rotations and reflection
                (periodic). Chemistry (H4) is reported without a G.
    COVARIANCE  the label belongs to physical channels (left vs right hand; sensor classes): no relabelling of the channels
                is a symmetry of the label, G = {identity}.

  For each problem: Aut = the qubit permutations that map every generator of the circuit onto itself (the observables are
  combinations of the generators, so Aut is also their symmetry group). Then
    equivariant      G_label (permutation part) is contained in Aut: every generator commutes with every R(g);
    over-symmetric   Aut is larger than G_label: the model is invariant under relabellings that the label is not;
    negation_ok      (DIAGONAL) every generator commutes with X_j for every j.

KNOWN-ANSWER CHECKS (run first, the script stops if one fails):
    the HVA of the open TFIM on 4 qubits {sum ZZ on bonds, sum X}: Aut = {id, reflection}, |Aut| = 2;
    {sum_{i<j} ZZ, sum X} on 4 qubits: |Aut| = 24 = 4!;
    {Z0Z1, X0, X1, X2} on 3 qubits, each its own generator: |Aut| = 1 (a swap moves X0 onto another generator);
    Z0Z1 is not invariant under X_0 conjugation, X0 is.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402


def permute(s: str, perm: tuple) -> str:
    """The string with qubit k moved to perm[k]."""
    out = ["I"] * len(s)
    for k, ch in enumerate(s):
        out[perm[k]] = ch
    return "".join(out)


def gen_key(g: dict, perm=None) -> frozenset:
    return frozenset(((permute(s, perm) if perm else s), round(c, 12)) for s, c in g.items())


def automorphisms(gens: list, n: int) -> list:
    keys = [gen_key(g) for _, g in gens]
    return [perm for perm in itertools.permutations(range(n))
            if all(gen_key(g, perm) == k for (_, g), k in zip(gens, keys))]


def chain_group(n: int, chain: str) -> list:
    ident = tuple(range(n))
    refl = tuple(n - 1 - k for k in range(n))
    if chain == "open":
        return [ident, refl]
    rots = [tuple((k + r) % n for k in range(n)) for r in range(n)]
    return sorted(set(rots + [tuple(refl[p[k]] for k in range(n)) for p in rots]))


def negation_ok(gens: list) -> bool:
    """X_j P X_j = -P when P has Z or Y on qubit j: a generator commutes with every X_j iff all its strings are I/X only,
    or its terms pair up with opposite signs (they never do here: unit coefficients)."""
    return all(set(s) <= {"I", "X"} for _, g in gens for s in g)


def label_group(d: dict):
    t, n = d["type"], d["n"]
    if t in ("GRAPH", "DIAGONAL"):
        return "S_n", math.factorial(n), list(itertools.permutations(range(n)))
    if t == "QUANTUM":
        if d["chain"] in ("open", "periodic"):
            G = chain_group(n, d["chain"])
            return ("D_n" if d["chain"] == "periodic" else "Z2 reflection"), len(G), G
        return "unknown (chemistry)", None, None
    return "trivial", 1, [tuple(range(n))]


def checks() -> None:
    n = 4
    tfim = [("ZZ", {"ZZII": 1.0, "IZZI": 1.0, "IIZZ": 1.0}), ("X", {"XIII": 1.0, "IXII": 1.0, "IIXI": 1.0, "IIIX": 1.0})]
    assert len(automorphisms(tfim, n)) == 2, "open TFIM HVA"
    allzz = {"".join("Z" if k in (i, j) else "I" for k in range(n)): 1.0 for i, j in itertools.combinations(range(n), 2)}
    assert len(automorphisms([("ZZ", allzz), tfim[1]], n)) == 24, "complete ZZ"
    three = [("a", {"ZZI": 1.0}), ("b", {"XII": 1.0}), ("c", {"IXI": 1.0}), ("d", {"IIX": 1.0})]
    assert len(automorphisms(three, 3)) == 1, "one bond: each X is its own generator, so only the identity fixes them all"
    assert not negation_ok([("a", {"ZZI": 1.0})]) and negation_ok([("b", {"XII": 1.0})]), "negation"
    print("known-answer checks: 4/4 pass")


def main(task_file: str, out: str) -> None:
    checks()
    tasks = [json.loads(l)["task"] for l in open(task_file)]
    seen, rows = set(), []
    for t in tasks:
        if t in seen:
            continue
        seen.add(t)
        d = P.load_problem(t)
        gens = P.generators(d)
        aut = automorphisms(gens, d["n"])
        gname, gsize, G = label_group(d)
        autset = set(aut)
        r = {"task": t, "type": d["type"], "n": d["n"], "group": d["group"], "k": len(gens),
             "gens": [name for name, _ in gens], "aut": len(aut), "G_label": gname, "G_size": gsize,
             "support_size": len(d["support"])}
        if G is not None:
            r["equivariant"] = all(g in autset for g in G)
            r["over_symmetric"] = len(aut) > len(G)
        if d["type"] == "DIAGONAL":
            r["negation_ok"] = negation_ok(gens)
        rows.append(r)
        print(t, r["aut"], gname, r.get("equivariant"), r.get("over_symmetric"), flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
