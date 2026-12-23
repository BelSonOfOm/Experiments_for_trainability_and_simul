"""toric_summaries.py — the three computable summaries of the Connectome's toric ideal, periodic TFIM.

WHAT THIS FILE DOES (plan approved by Charbel, 17 Nov 2026; decisions of 9 Nov 20:05-20:37 in LAYER0/LOG.md)
Connections entering the toric ideal: layer 0's edges and triangles of the intrinsic Čech filtration, and the
loss/update connection g on all training inputs; the one-vertex connections are left out (Charbel, 9 Nov 16:22).
  1. entry_radii        the distinct radii at which an edge or a triangle enters the filtration; the toric ideal can
                        change only there (Charbel, 9 Nov 20:37);
  2. quadratic_counts   at every entry radius, the number of quadratic relations t_e t_f = t_e' t_f', by type
                        (edge.edge, edge.triangle, triangle.triangle): pairs of connections are grouped by the multiset
                        of inputs they cover; k pairs on the same multiset b give k - 1 independent relations (the k
                        degree-2 monomials all map to x^b). Computed incrementally as connections enter. g is never part
                        of one: with N = 112 a pair containing g covers 113 or more input slots, which no other pair does.
  3. markov_filtration  4ti2 `markov` (Hemmecke & Malkin) on the incidence matrix (inputs x connections) at every entry
                        radius in order; number of generators and their degrees; stops at the first run over 150 s and
                        records that radius (Charbel, 9 Nov 20:37). Resumable: radii already in markov.csv are skipped.
  4. local_betti        beta_{i,b} = dim H~_{i-1}(K^b; Q) with K^b = {F subset of connections : b - sum_F a_e lies in the
                        semigroup of the connections} (Aramova-Herzog 1996; Briales-Campillo-Marijuan-Pison 1998;
                        Miller & Sturmfels, Combinatorial Commutative Algebra, Thm 9.2), at r*, for b a sum of two or three
                        connections on at most 6 inputs with no entry above 2; cap 300 s per problem (raised from 150 s
                        by Charbel, 17 Nov), cutoff recorded (Charbel, 9 Nov 20:32-20:37). Order of examination: two-sums, then three-sums, connections in
                        filtration order.
KNOWN-ANSWER CHECKS: Charbel's hand cases of 26 Oct — 4-cycle (one relation, Betti numbers 1, 1), triangle (ideal 0);
the 4-vertex example of 9 Nov (two generators, Betti numbers (2, 1)) by 4ti2 and by the fibre formula summed over all
multidegrees with entries <= 3; incremental quadratic count = count from scratch at r*; on multidegrees of 4 or 5 inputs
(no factorisation into three connections exists there) beta_{1,b} = k_b - 1.
Run:  python3 toric_summaries.py checks
      python3 toric_summaries.py quadratics TASK
      python3 toric_summaries.py markov TASK BUDGET_SECONDS     (resumable; call again until "done")
      python3 toric_summaries.py betti TASK
Outputs in results/toric/: quadratics.csv, markov.csv, local_betti.csv, local_betti_coverage.csv,
known_answer_checks.csv, run.log.
"""
from __future__ import annotations

import csv
import itertools
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from connectome_build import load_layers, optimal_radius, layer0_at_radius   # noqa: E402  (unchanged)
from layer0_build import intrinsic_cech                                     # noqa: E402  (unchanged)
from layer0_concentration import tfim_task_ids                              # noqa: E402  (unchanged)

OUT = HERE.parent / "results" / "toric"
def _find_markov() -> Path:
    """WHAT: the 4ti2 `markov` program: from passagemath-latte-4ti2 if installed, else on the PATH (as `markov` or
    Debian's `4ti2-markov`; e.g. NixOS's _4ti2 package in a nix-shell). Added 17 Nov."""
    import shutil
    try:
        import sage_wheels
        cand = Path(list(sage_wheels.__path__)[0]) / "bin" / "markov"
        if cand.exists():
            return cand
    except ImportError:
        pass
    for name in ("markov", "4ti2-markov"):
        if shutil.which(name):
            return Path(shutil.which(name))
    return Path("markov")


MARKOV = _find_markov()
BIN_4TI2 = MARKOV.parent
CAP = 150            # seconds (Charbel, 9 Nov)
MARKOV_MEM = 3 << 30  # bytes of address space for one 4ti2 run (Charbel, 21 Nov 15:42: on the servers one run reached
                      # 26-27 GB and the kernel killed it; a run over this cap counts as not finished, like one over CAP)
BETTI_CAP = 300      # seconds for the local Betti numbers (Charbel, 17 Nov 11:26: raised from 150)
MAX_MULTISETS = 8_000_000   # memory stop for the quadratic count (about 1.2 GB on a 4 GB machine; 17 Nov)
MAX_INPUTS, MAX_ENTRY = 6, 2
TYPE = {4: "edge.edge", 5: "edge.triangle", 6: "triangle.triangle"}


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def append_rows(path: Path, rows: list) -> None:
    """WHAT: append rows to a CSV (header written once)."""
    if not rows:
        return
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 1. the filtration
def filtration(task: str) -> dict:
    """WHAT: N, r*, and the edges and triangles in order of entry, each with its entry radius."""
    d = load_layers(task)
    st = intrinsic_cech(d["D"])
    r_star = optimal_radius([iv for dim in (0, 1) for iv in st.persistence_intervals_in_dimension(dim)])[0]
    simplices = sorted(((v, tuple(s)) for s, v in st.get_filtration() if len(s) in (2, 3)))
    return {"task": task, "n": d["n"], "window": d["window"], "N": len(d["h"]), "r_star": r_star,
            "simplices": simplices}


def entry_radii(f: dict) -> list:
    """WHAT: the distinct entry radii, increasing."""
    return sorted({v for v, _ in f["simplices"]})


# ---------------------------------------------------------------- 2. quadratic relations
def quadratic_counts(f: dict, max_radius: float = float("inf"), seconds: float = CAP) -> list:
    """WHAT: one row per entry radius: number of quadratic relations by type, edges and triangles present.
    HOW: fibre[b] = number of pairs covering the multiset b so far; a new pair on a b already reached adds one.
    STOP: radii in order up to max_radius; the whole filtration (about 234 000 connections at n = 4) is out of reach,
    so the run stops after `seconds` (the 150 s rule of 9 Nov 20:37 for 4ti2, applied here, 17 Nov) or when more
    than MAX_MULTISETS multisets are stored (memory), and the last row records which ("time" or "memory")."""
    fibre, Q, present, rows = defaultdict(int), defaultdict(int), [], []
    n_e = n_t = 0
    t0 = time.time()
    for radius, group in itertools.groupby(f["simplices"], key=lambda x: x[0]):
        if radius > max_radius + 1e-12:
            break
        if time.time() - t0 > seconds or len(fibre) > MAX_MULTISETS:
            rows[-1]["stopped_after_this_radius"] = "time" if time.time() - t0 > seconds else "memory"
            break
        for _, c in group:
            for e in present:
                b = tuple(sorted(c + e))
                if fibre[b]:
                    Q[TYPE[len(b)]] += 1
                fibre[b] += 1
            present.append(c)
            n_e, n_t = n_e + (len(c) == 2), n_t + (len(c) == 3)
        rows.append({"task_id": f["task"], "n": f["n"], "window": f["window"], "radius": radius, "edges": n_e,
                     "triangles": n_t, **{t: Q[t] for t in TYPE.values()}, "total": sum(Q.values()),
                     "stopped_after_this_radius": False})
    return rows


def quadratic_from_scratch(conns: list) -> dict:
    """WHAT: the same count, all pairs at once (for the check)."""
    fibre = defaultdict(int)
    for e, c in itertools.combinations(conns, 2):
        fibre[tuple(sorted(e + c))] += 1
    Q = defaultdict(int)
    for b, k in fibre.items():
        Q[TYPE[len(b)]] += k - 1
    return Q


# ---------------------------------------------------------------- 3. 4ti2 markov
def markov(N: int, conns: list, seconds: float) -> dict:
    """WHAT: run 4ti2 markov on the incidence matrix (rows inputs, columns connections); count and degrees.
    Degree of a generator u = (sum of its positive part, sum of its negative part), i.e. the t-degrees of its two sides."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "A"
        A = np.zeros((N, len(conns)), dtype=int)
        for j, c in enumerate(conns):
            A[list(c), j] = 1
        with open(str(p) + ".mat", "w") as fh:
            fh.write(f"{N} {len(conns)}\n" + "\n".join(" ".join(map(str, r)) for r in A) + "\n")
        env = dict(os.environ, PATH=f"{BIN_4TI2}:{os.environ.get('PATH', '')}")
        t = time.time()
        # own process group, killed whole on timeout: on NixOS `markov` is a wrapper whose child kept running after
        # the wrapper was killed, so one run lasted 9647 s (fix, 17 Nov)
        proc = subprocess.Popen([str(MARKOV), "-q", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env=env, start_new_session=True,
                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (MARKOV_MEM, MARKOV_MEM)))
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return {"finished": False, "seconds": round(time.time() - t, 1)}
        sec = round(time.time() - t, 1)
        if sec > seconds:
            return {"finished": False, "seconds": sec}
        # 21 Nov: a run killed or stopped by the memory cap leaves no A.mar; say so instead of failing on the file
        if proc.returncode != 0 or not Path(str(p) + ".mar").exists():
            return {"finished": False, "seconds": sec, "exit_code": proc.returncode}
        lines = open(str(p) + ".mar").read().split("\n")
        k = int(lines[0].split()[0])
        gens = [np.array(list(map(int, l.split()))) for l in lines[1:1 + k]]
    degs = defaultdict(int)
    for u in gens:
        a, b = int(u[u > 0].sum()), int(-u[u < 0].sum())
        degs[f"{min(a, b)}-{max(a, b)}"] += 1
    return {"finished": True, "seconds": sec, "generators": k,
            "degrees": " ".join(f"{d}:{c}" for d, c in sorted(degs.items()))}


def markov_filtration(f: dict, budget: float) -> str:
    """WHAT: markov at every entry radius in order, resuming after the radii already in markov.csv; stops at the
    first run over CAP s (recorded, then "stopped") or when the budget of this call is spent ("paused")."""
    path = OUT / "markov.csv"
    done = [r for r in csv.DictReader(open(path))] if path.exists() else []
    mine = [r for r in done if r["task_id"] == f["task"]]
    if any(r["finished"] == "False" or float(r["seconds"] or 0) > CAP for r in mine):
        return "stopped earlier"
    done_radii = {float(r["radius"]) for r in mine}
    g = tuple(range(f["N"]))
    t0, present = time.time(), []
    for radius, group in itertools.groupby(f["simplices"], key=lambda x: x[0]):
        present += [c for _, c in group]
        if radius in done_radii:
            continue
        if time.time() - t0 > budget - CAP:
            return "paused"
        res = markov(f["N"], present + [g], CAP)
        append_rows(path, [{"task_id": f["task"], "n": f["n"], "window": f["window"], "radius": radius,
                            "connections": len(present) + 1, **{"generators": "", "degrees": ""}, **res}])
        if not res["finished"]:
            return f"stopped at radius {radius} (run over {CAP} s)"
    return "done"


# ---------------------------------------------------------------- 4. local Betti numbers
def betti_engine(conns: list):
    """WHAT: in_semigroup(b) and local_betti(b) for the semigroup generated by `conns` (vertex tuples)."""
    by_vertex = defaultdict(list)
    for c in conns:
        for v in c:
            by_vertex[v].append(c)

    @lru_cache(maxsize=None)
    def in_semigroup(b: tuple) -> bool:          # b: sorted tuple of (vertex, multiplicity)
        if not b:
            return True
        bd = dict(b)
        v = b[0][0]                               # every factorisation uses a connection through the first vertex
        for c in by_vertex[v]:
            if all(bd.get(u, 0) >= 1 for u in c):
                r = dict(bd)
                for u in c:
                    r[u] -= 1
                if in_semigroup(tuple(sorted((u, m) for u, m in r.items() if m))):
                    return True
        return False

    def minus(bd: dict, F) -> tuple | None:
        r = dict(bd)
        for c in F:
            for u in c:
                r[u] = r.get(u, 0) - 1
                if r[u] < 0:
                    return None
        return tuple(sorted((u, m) for u, m in r.items() if m))

    def complex_Kb(bd: dict) -> list:
        """WHAT: the faces of K^b, by size (faces of size 0, 1, 2, ...)."""
        if not in_semigroup(tuple(sorted(bd.items()))):
            return []                             # the void complex: b is not in the semigroup, every H~ is 0
        cand = sorted({c for v in bd for c in by_vertex[v] if all(bd.get(u, 0) >= 1 for u in c)})
        faces = [[()]]
        while faces[-1]:
            nxt = set()
            for F in faces[-1]:
                start = cand.index(F[-1]) + 1 if F else 0
                for c in cand[start:]:
                    G = F + (c,)
                    r = minus(bd, G)
                    if r is not None and in_semigroup(r):
                        nxt.add(G)
            faces.append(sorted(nxt))
        return faces[:-1]

    def reduced_homology(faces: list) -> list:
        """WHAT: dim H~_{j}(K) for j = -1, 0, 1, ... (rational coefficients, ranks of boundary matrices)."""
        ranks = [0]
        for k in range(1, len(faces)):
            idx = {F: i for i, F in enumerate(faces[k - 1])}
            M = np.zeros((len(faces[k - 1]), len(faces[k])))
            for j, F in enumerate(faces[k]):
                for s in range(len(F)):
                    M[idx[F[:s] + F[s + 1:]], j] = (-1) ** s
            ranks.append(int(np.linalg.matrix_rank(M)) if M.size else 0)
        ranks.append(0)
        return [len(faces[k]) - ranks[k] - ranks[k + 1] for k in range(len(faces))]   # index k <-> H~_{k-1}

    def local_betti(bd: dict) -> dict:
        """WHAT: {i: beta_{i,b}} for i >= 0 with beta != 0; beta_{i,b} = dim H~_{i-1}(K^b)."""
        faces = complex_Kb(bd)
        h = reduced_homology(faces) if faces else []
        return {i: x for i, x in enumerate(h) if x}

    return in_semigroup, local_betti


def candidate_multidegrees(conns: list, deadline: float = float("inf")):
    """WHAT: yields each multidegree b (dict vertex -> multiplicity) once: sums of two connections, then of three,
    on at most MAX_INPUTS inputs with no entry above MAX_ENTRY, connections in filtration order."""
    seen = set()
    for size in (2, 3):
        for count, combo in enumerate(itertools.combinations_with_replacement(range(len(conns)), size)):
            if count % 100_000 == 0 and time.time() > deadline:   # checked here too: most three-sums are rejected
                return                                             # without being yielded (fix, 17 Nov)
            bd = defaultdict(int)
            for j in combo:
                for v in conns[j]:
                    bd[v] += 1
            if len(bd) > MAX_INPUTS or max(bd.values()) > MAX_ENTRY:
                continue
            key = tuple(sorted(bd.items()))
            if key not in seen:
                seen.add(key)
                yield size, dict(bd)


def local_betti_run(f: dict) -> None:
    """WHAT: the local Betti numbers at r*, with the 150 s cap; writes local_betti.csv and the coverage row."""
    conns = [c for v, c in f["simplices"] if v <= f["r_star"] + 1e-12]   # g covers 112 inputs: never inside b
    _, lb = betti_engine(conns)
    rows, t0, examined, cut, last_size = [], time.time(), {2: 0, 3: 0}, None, 2
    for size, bd in candidate_multidegrees(conns, t0 + BETTI_CAP):
        if time.time() - t0 > BETTI_CAP:
            cut = size
            break
        examined[size] += 1
        last_size = size
        for i, beta in lb(bd).items():
            if i >= 1:
                rows.append({"task_id": f["task"], "n": f["n"], "window": f["window"],
                             "b": " ".join(f"{v}:{m}" for v, m in sorted(bd.items())), "inputs": len(bd),
                             "from_sum_of": size, "i": i, "beta": beta})
    if cut is None and time.time() - t0 > BETTI_CAP:   # the generator stopped at the deadline
        cut = last_size
    append_rows(OUT / "local_betti.csv", rows)
    append_rows(OUT / "local_betti_coverage.csv", [{
        "task_id": f["task"], "n": f["n"], "window": f["window"], "connections_at_r_star": len(conns),
        "examined_two_sums": examined[2], "examined_three_sums": examined[3],
        "cut_off": "none" if cut is None else f"during {cut}-sums after {BETTI_CAP} s",
        "seconds": round(time.time() - t0, 1)}])
    log(f"betti {f['task']}: examined {examined}, cut {cut}, {len(rows)} nonzero beta_(i>=1,b)")


# ---------------------------------------------------------------- checks
def checks() -> list:
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok), "detail": str(detail)})

    def all_betti(N, conns, max_entry=3):
        _, lb = betti_engine(conns)
        tot = defaultdict(int)
        for b in itertools.product(range(max_entry + 1), repeat=N):
            for i, x in lb({v: m for v, m in enumerate(b) if m}).items():   # b = 0 included: beta_0 = 1 there
                tot[i] += x
        return dict(sorted(tot.items()))

    c4 = [(0, 1), (1, 2), (2, 3), (0, 3)]
    ex = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 1, 2), (0, 1, 2, 3)]
    m = markov(4, c4, 60); add("4-cycle: 4ti2 gives 1 generator", m.get("generators") == 1, m)
    b = all_betti(4, c4); add("4-cycle: Betti numbers (1, 1) [beta_0 = 1, beta_1 = 1]", b == {0: 1, 1: 1}, b)
    m = markov(3, [(0, 1), (1, 2), (0, 2)], 60); add("triangle: 4ti2 gives 0 generators", m.get("generators") == 0, m)
    b = all_betti(3, [(0, 1), (1, 2), (0, 2)]); add("triangle: ideal 0 (only beta_0 = 1)", b == {0: 1}, b)
    m = markov(4, ex, 60); add("4-vertex example: 4ti2 gives 2 generators", m.get("generators") == 2, m)
    b = all_betti(4, ex); add("4-vertex example: Betti numbers (2, 1)", b == {0: 1, 1: 2, 2: 1}, b)
    add("4-cycle: quadratic count 1", sum(quadratic_from_scratch(c4).values()) == 1)
    add("triangle: quadratic count 0", sum(quadratic_from_scratch([(0, 1), (1, 2), (0, 2)]).values()) == 0)

    task = sorted(t for t in tfim_task_ids() if ":TFIM-periodic:n=4:" in t)[0]
    f = filtration(task)
    rows = quadratic_counts(f, max_radius=f["r_star"], seconds=float("inf"))
    at = [r for r in rows if r["radius"] <= f["r_star"] + 1e-12][-1]
    conns = [c for v, c in f["simplices"] if v <= f["r_star"] + 1e-12]
    Qs = quadratic_from_scratch(conns)
    add(f"{task}: incremental quadratic count = from scratch at r*",
        all(at[t] == Qs[t] for t in TYPE.values()), {t: (at[t], Qs[t]) for t in TYPE.values()})
    fibre = defaultdict(int)
    for e, c in itertools.combinations(conns, 2):
        fibre[tuple(sorted(e + c))] += 1
    _, lb = betti_engine(conns)
    sample = [b for b in fibre if len(b) in (4, 5) and len(set(b)) <= MAX_INPUTS][:300]
    bad = []
    for b in sample:
        bd = defaultdict(int)
        for v in b:
            bd[v] += 1
        if max(bd.values()) > MAX_ENTRY:
            continue
        if lb(dict(bd)).get(1, 0) != fibre[b] - 1:
            bad.append(b)
    add(f"{task}: beta_(1,b) = k_b - 1 on 4- and 5-input multidegrees ({len(sample)} examined)", not bad, bad[:5])
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    log(f"=== toric_summaries.py {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")
    if cmd == "checks":
        res = checks()
        with open(OUT / "known_answer_checks.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["check", "pass", "detail"]); w.writeheader(); w.writerows(res)
        for r in res:
            log(f"{'PASS' if r['pass'] else 'FAIL'}  {r['check']}  {r['detail']}")
        log(f"known-answer checks: {sum(r['pass'] for r in res)} / {len(res)} pass")
        return
    f = filtration(sys.argv[2])
    if cmd == "quadratics":
        path = OUT / "quadratics.csv"
        old = [r for r in csv.DictReader(open(path))] if path.exists() else []
        if any(r["task_id"] == f["task"] for r in old):
            log(f"quadratics {f['task']}: already done, skipped"); return
        rows = [r for r in old if r["task_id"] != f["task"]] + quadratic_counts(f)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        last = [r for r in rows if r["task_id"] == f["task"] and float(r["radius"]) <= f["r_star"] + 1e-12][-1]
        log(f"quadratics {f['task']}: {len(entry_radii(f))} entry radii; at r* {last}")
    elif cmd == "markov":
        log(f"markov {f['task']}: {markov_filtration(f, float(sys.argv[3]))}")
    elif cmd == "betti":
        cov = OUT / "local_betti_coverage.csv"
        done = [r for r in csv.DictReader(open(cov))] if cov.exists() else []
        if any(r["task_id"] == f["task"] and float(r["seconds"]) >= BETTI_CAP for r in done):
            log(f"betti {f['task']}: already done at {BETTI_CAP} s, skipped"); return
        local_betti_run(f)


if __name__ == "__main__":
    main()
