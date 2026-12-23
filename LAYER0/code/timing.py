"""timing.py — how much computing the full circuit dataset needs, step by step, so that the cluster request has numbers.

WHAT THIS FILE DOES (plan approved by Charbel, 19 Nov 2026, 09:25-10:35; see LAYER0/LOG.md)
Problems measured: one per group of data_final (the 58 groups of TME4), the one with the largest n (then the largest
training set), plus, for the spin-chain groups, the n = 12 problem with the other boundary (open or periodic), since the
depth of the circuit depends on it. Every step of the pipeline (pipeline.py) runs on that problem, or on a slice of it
when the whole step would exceed its cap; the measured time is scaled to the full run of that problem; each measured
problem stands for every problem of its group (and boundary), so the projections are upper bounds.
Steps and what is scaled (per problem; "core" = one processor core, the run uses one thread):
  load, encode, content          measured once;
  layer0_fgw                     time per FGW pair on a random sample of pairs, times N(N-1)/2;
  layer0_cech                    intrinsic Čech filtration on the full distance matrix when its FGW cost fits the
                                 layer-0 budget, else on m and m/2 random inputs, growth exponent fitted, scaled to N;
                                 memory of the triangles reported with it;
  circuit_build                  the gates (a non-commuting generator is diagonalised once up to 2^10 amplitudes);
  dla                            dimension of g by closure (capped; "at least" when the cap is hit);
  krylov                         dimension of the invariant subspace of two input states (capped);
  depth_qfim                     saturated QFIM rank of two input states (capped); the rule takes the largest over all
                                 training inputs, so the time per state is scaled by N;
  train_eval                     one loss-and-gradient evaluation at each depth (below, at, above), times 1 000
                                 evaluations (500 training steps, 500 variance starts) and the number of observables;
  presheaf                       one draw (forward run + kernels) at each depth, times 501 draws and the observables;
  purities                       g-purities of every training input and of the observables (when dim g finished);
  action_C                       ||[G_a, M(x_i)]|| on 3 inputs, scaled by N;
  commutant                      one draw of the simultaneous block diagonalisation, times 2 (two draws must agree);
  connectome_zhou                one Zhou spectrum, times (1 + k) readings and 3 depths;
  toric_quadratic, toric_betti   the quadratic relations at r*; the local Betti numbers over all sums of two connections
                                 at r* (time per multidegree on a sample, times their number).
Outputs in LAYER0/results/timing/: timing.csv (one row per problem and step), depths.csv, summary.md, run.log.
Run, from LAYER0/code, in the nix-shell of 17 Nov:
      python3 timing.py checks                       the known-answer checks of pipeline.py (stop if one fails)
      python3 timing.py run [--shard I/K] [--cap S]  every sampled problem not yet measured, one subprocess each
      python3 timing.py summary                      summary.md from timing.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one core: measured seconds are core-seconds

import csv
import itertools
import json
import math
import resource
import sqlite3
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                                               # noqa: E402
from toric_summaries import betti_engine, quadratic_from_scratch, MAX_INPUTS, MAX_ENTRY   # noqa: E402  (unchanged)

OUT = HERE.parent / "results" / "timing"
CAP = 45.0                 # seconds per capped step
LAYER0_BUDGET = 240.0      # seconds of FGW allowed for the full distance matrix of one measured problem
CECH_MAX = 300             # inputs at most in a Čech filtration built here (the triangles grow as N^3, their values as N^4)
CHILD_TIMEOUT = 5400       # seconds for one measured problem
FIELDS = ["task_id", "type", "group", "n", "N_train", "step", "measured_s", "unit", "units_full", "projected_core_h",
          "peak_rss_mb", "capped", "note"]


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def append(path: Path, rows: list, fields: list) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


# ================================================================ which problems
def all_tasks() -> list:
    db = sqlite3.connect(P.DATA / "harvest.sqlite")
    try:
        return db.execute("SELECT task_id, problem_type, group_id, n_qubits, n_train FROM task ORDER BY task_id").fetchall()
    finally:
        db.close()


def sample() -> list:
    """WHAT: [(task_id, represented task ids)]: per group the problem with the largest n, then the largest training set,
    then the task id; for the spin-chain groups also the n = 12 problem with the other boundary (same model, cut, window)
    when it exists; each measured problem represents its group (spin chains: its group and boundary)."""
    rows = all_tasks()
    by_group = defaultdict(list)
    for r in rows:
        by_group[r[2]].append(r)
    ids = {r[0] for r in rows}
    out = []
    for g, rs in sorted(by_group.items()):
        rs.sort(key=lambda r: (r[3], r[4], r[0]))
        pick = rs[-1][0]
        chain = P.chain_of(pick)
        if chain is None:
            out.append((pick, [r[0] for r in rs]))
            continue
        other = pick.replace("-periodic:", "-open:") if chain == "periodic" else pick.replace("-open:", "-periodic:")
        for t in ([pick, other] if other in ids else [pick]):
            ch = P.chain_of(t)
            out.append((t, [r[0] for r in rs if P.chain_of(r[0]) == ch]))
    return out


# ================================================================ one problem
def measure(task_id: str, cap: float) -> None:
    """WHAT: every step on one problem; rows appended to timing.csv, the depth row to depths.csv."""
    rows = []
    info = {"task_id": task_id}
    rng = np.random.default_rng(20261119)

    def row(step, seconds, unit, units_full, capped=False, note=""):
        rows.append({**info, "step": step, "measured_s": round(seconds, 4), "unit": unit, "units_full": units_full,
                     "projected_core_h": round(seconds / max(1, unit_count(unit)) * units_full / 3600.0, 6),
                     "peak_rss_mb": round(rss_mb(), 1), "capped": capped, "note": note})

    def unit_count(unit):
        return int(unit.split(":")[1]) if unit.startswith("per:") else 1

    def step(name, fn):
        try:
            return fn()
        except Exception as e:                                      # a failed step is recorded, the others go on
            rows.append({**info, "step": name, "measured_s": "", "unit": "", "units_full": "", "projected_core_h": "",
                         "peak_rss_mb": round(rss_mb(), 1), "capped": "", "note": f"ERROR {type(e).__name__}: {e}"})
            log(f"{task_id} {name}: ERROR {e}\n{traceback.format_exc()}")
            return None

    try:
        _measure(task_id, cap, rows, info, rng, row, step)
    except Exception as e:
        rows.append({**info, "step": "failed", "measured_s": "", "unit": "", "units_full": "", "projected_core_h": "",
                     "peak_rss_mb": round(rss_mb(), 1), "capped": "", "note": f"ERROR {type(e).__name__}: {e}"})
        log(f"{task_id}: ERROR {e}\n{traceback.format_exc()}")
    finally:
        rows.append({**info, "step": "end", "measured_s": "", "unit": "", "units_full": "", "projected_core_h": "",
                     "peak_rss_mb": round(rss_mb(), 1), "capped": "", "note": ""})
        append(OUT / "timing.csv", rows, FIELDS)
        log(f"{task_id}: done ({len(rows)} rows, peak {rss_mb():.0f} MB)")


def _measure(task_id, cap, rows, info, rng, row, step):
    t = time.time()
    d = P.load_problem(task_id)
    tr = np.flatnonzero(d["split"] == "TRAIN")
    N, n = len(tr), d["n"]
    info.update({"type": d["type"], "group": d["group"], "n": n, "N_train": N})
    row("load", time.time() - t, "once", 1)

    t = time.time()
    st = P.encode(d, tr)
    row("encode", time.time() - t, "once", 1)

    t = time.time()
    c = P.content(d, tr, st)
    scales = P.content_scales(c["blochs"], c["V"])
    wir = [P.wiring_distance(d["paulis"][i], n) for i in tr]
    row("content", time.time() - t, "once", 1,
        note=f"scale_B={scales[0]:.4g} scale_V={scales[1]:.4g} types={len(c['types'])}")

    # ---------------- layer 0
    pairs_all = N * (N - 1) // 2
    pairs = list(itertools.combinations(range(N), 2))
    rng.shuffle(pairs)
    pairs = pairs[:min(200, len(pairs))]
    t = time.time()
    for i, j in pairs:
        P.fgw_pair(c, wir, i, j, scales)
    t_pair = (time.time() - t) / len(pairs)
    row("layer0_fgw", t_pair * len(pairs), f"per:{len(pairs)}", pairs_all)

    def cech_on(m):
        sub = np.sort(rng.choice(N, size=m, replace=False)) if m < N else np.arange(N)
        cs = {"blochs": c["blochs"][sub], "V": c["V"][sub]}
        D = P.distance_matrix(cs, [wir[i] for i in sub], scales)
        r0 = rss_mb()
        t0 = time.time()
        stree = P.intrinsic_cech(D)
        return D, stree, time.time() - t0, rss_mb() - r0, sub

    if N <= CECH_MAX and pairs_all * t_pair <= LAYER0_BUDGET:
        D, stree, t_cech, mem, sub = cech_on(N)
        m = N
        row("layer0_cech", t_cech, "once", 1, note=f"full, {N} inputs, rss increase {mem:.0f} MB")
    else:
        m = max(60, int((1 + math.sqrt(1 + 8 * LAYER0_BUDGET / t_pair)) / 2))
        m = min(m, N, CECH_MAX)
        _, _, t_half, mem_half, _ = cech_on(max(30, m // 2))
        D, stree, t_cech, mem, sub = cech_on(m)
        expo = math.log(max(t_cech, 1e-6) / max(t_half, 1e-6)) / math.log(m / max(30, m // 2))
        expo = min(5.0, max(2.0, expo))                     # fitted on two sizes; kept within [2, 5]
        row("layer0_cech", t_cech, "once", (N / m) ** expo, capped=True,
            note=f"subsample {m} of {N}, growth exponent {expo:.2f}; triangles at N: {N ** 3 / 6:.3g}; "
                 f"rss increase {mem:.0f} MB at m, x{(N / m) ** 3:.3g} by triangle count")
    r_star = P.radius_of(stree)[0]                         # option A (19 Nov 12:11)
    l0 = P.layer0_at_radius(stree, r_star)
    conns0 = sorted(l0["edges"]) + sorted(l0["triangles"])
    scale0 = N / m                                          # layer-0 sizes below are on m inputs

    # ---------------- circuit
    t = time.time()
    gens = P.generators(d)
    circ = P.Circuit(gens, n)
    k = circ.k
    n_obs = k + 2
    row("circuit_build", time.time() - t, "once", 1,
        note="generators: " + ", ".join(f"{name}({len(g)}, {gt.kind})" for (name, g), gt in zip(gens, circ.gates)))

    t = time.time()
    lb = P.lie_basis(gens, deadline=time.time() + cap)
    row("dla", time.time() - t, "once", 1, capped=not lb["finished"],
        note=f"dim g {'=' if lb['finished'] else '>='} {lb['dim']}")

    t = time.time()
    kd = P.krylov_dim(circ, st[:, :2], deadline=time.time() + cap)
    row("krylov", time.time() - t, "once", 1, capped=not kd["finished"],
        note=f"dim {'=' if kd['finished'] else '>='} {kd['dim']}")

    bound = 2 * kd["dim"] - 2 if kd["finished"] else None
    if lb["finished"]:
        bound = lb["dim"] if bound is None else min(bound, lb["dim"])
    sats, t_states = [], []
    for j in range(2):
        t = time.time()
        sats.append(P.qfim_saturation(circ, st[:, j], rng, deadline=time.time() + cap / 2, bound=bound))
        t_states.append(time.time() - t)
    R = max(s["rank"] for s in sats)
    depths = P.depths_from_rank(R, k)
    fin = all(s["finished"] for s in sats)
    row("depth_qfim", sum(t_states), "per:2", N, capped=not fin,
        note=f"ranks {[s['rank'] for s in sats]} ({', '.join(s['how'] for s in sats)}), bound {bound}, depths {depths}")
    append(OUT / "depths.csv", [{"task_id": task_id, "type": d["type"], "n": n, "k": k,
                                 "dim_g": lb["dim"], "dim_g_finished": lb["finished"], "krylov_dim": kd["dim"],
                                 "krylov_finished": kd["finished"], "rank_bound": bound,
                                 "ranks": " ".join(str(s["rank"]) for s in sats), "ranks_finished": fin,
                                 "L_below": depths["below"], "L_at": depths["at"], "L_above": depths["above"]}],
           ["task_id", "type", "n", "k", "dim_g", "dim_g_finished", "krylov_dim", "krylov_finished", "rank_bound",
            "ranks", "ranks_finished", "L_below", "L_at", "L_above"])

    # ---------------- training and variance
    y = d["y"][tr]
    w = np.full(k, 1.0 / k)
    t = time.time()
    circ.loss_and_grad(st, y, rng.uniform(0, 2 * math.pi, size=(1, k)), w)
    per_round = time.time() - t
    t_eval, capped = {}, False
    for lab in ("below", "at", "above"):
        est = per_round * depths[lab]
        if est <= cap:
            t = time.time()
            circ.loss_and_grad(st, y, rng.uniform(0, 2 * math.pi, size=(depths[lab], k)), w)
            t_eval[lab] = time.time() - t
        else:
            t_eval[lab], capped = est, True
    proj = 1000 * n_obs * sum(t_eval.values())
    row("train_eval", sum(t_eval.values()), "once", proj / max(sum(t_eval.values()), 1e-12), capped=capped,
        note=f"seconds per evaluation {', '.join(f'{a} {b:.3g}' for a, b in t_eval.items())}; {n_obs} observables")

    # ---------------- presheaf
    def presheaf():
        t0 = time.time()
        out = circ.run(st, rng.uniform(0, 2 * math.pi, size=(depths["at"], k)))
        t_fwd_at = time.time() - t0
        t0 = time.time()
        P.presheaf_kernels(out, d)
        t_kern = time.time() - t0
        draw = {lab: t_fwd_at * depths[lab] / depths["at"] + t_kern for lab in depths}
        row("presheaf", t_fwd_at + t_kern, "once", 501 * n_obs * sum(draw.values()) / (t_fwd_at + t_kern),
            note=f"forward {t_fwd_at:.3g} s at L={depths['at']}, kernels {t_kern:.3g} s ({len(P.sigmas(d)['block'])} blocks)")
    step("presheaf", presheaf)

    # ---------------- purities
    def purities():
        if not lb["finished"]:
            row("purities", 0.0, "once", 0, capped=True, note="not computed: dim g did not finish within the cap")
            return
        t0 = time.time()
        obs_p = [P.observable_pauli(gens, wv) for wv in P.observables(k).values() if wv is not None]
        P.purities(lb["basis"], n, st, obs_p)
        row("purities", time.time() - t0, "once", 1)
    step("purities", purities)

    # ---------------- layer 1
    sub3 = tr[:min(3, N)]
    box = {}

    def action():
        t0 = time.time()
        box["C3"] = P.action_C(d, sub3, gens)
        row("action_C", time.time() - t0, f"per:{len(sub3)}", N)
    step("action_C", action)
    C3 = box.get("C3", np.ones((len(sub3), k)))

    def commutant():
        sig = json.dumps([n, sorted(sorted(g) for _, g in gens)])
        cache_path = OUT / "commutant_cache.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        if sig in cache:
            sec, note = cache[sig]
            row("commutant", sec, "per:1", 2, note=note + " (same generators as an earlier problem: time reused)")
            return
        t0 = time.time()
        try:
            cm = P.commutant_sbd_g(gens, n, np.random.default_rng(1))
            note = f"dim C {cm['dim_C']}, blocks {cm['n_blocks']}"
        except RuntimeError as e:                    # the algorithm's own consistency check: the time still counts
            note = f"CHECK FAILED ({e}): the commutant of these generators needs attention"
        sec = time.time() - t0
        cache[sig] = [sec, note]
        cache_path.write_text(json.dumps(cache))
        row("commutant", sec, "per:1", 2, note=note)
    step("commutant", commutant)

    # ---------------- Connectome spectra (on the m inputs of layer 0)
    def zhou():
        Cm = np.tile(C3, (math.ceil(m / len(C3)), 1))[:m]           # values do not change the cost
        conns1 = P.layer1_connections(m, depths["at"], gens, d["type"] in P.ENCODED, Cm, "fixed")
        conns, weights, skipped = P.connectome_weights(D, l0, conns1, gens)
        key = next(iter(weights))
        t0 = time.time()
        np.linalg.eigvalsh(P.zhou_laplacian(m, conns, weights[key]))
        t_one = time.time() - t0
        row("connectome_zhou", t_one, "once", (1 + k) * 3 * scale0 ** 3,
            note=f"{len(conns0)} layer-0 connections at r* on {m} inputs; readings skipped {skipped}")
    step("connectome_zhou", zhou)

    # ---------------- toric at r*
    def toric():
        C = len(conns0)
        t0 = time.time()
        if C <= 3000:
            quadratic_from_scratch(conns0)
            tq, note = time.time() - t0, f"{C} connections at r* (on {m} inputs)"
            row("toric_quadratic", tq, "once", scale0 ** 4, note=note + "; scaled by (N/m)^4 if subsampled")
        else:
            sample_pairs = 200_000
            for _ in range(sample_pairs):
                a, b = rng.integers(C), rng.integers(C)
                tuple(sorted(conns0[a] + conns0[b]))
            tq = time.time() - t0
            row("toric_quadratic", tq, f"per:{sample_pairs}", C * (C - 1) / 2 * scale0 ** 4, capped=True,
                note=f"{C} connections at r* (on {m} inputs): sampled pairs")
        t0 = time.time()
        count, mds = 0, []
        deadline = time.time() + cap
        stopped = False
        for a in range(C):
            if time.time() > deadline:
                stopped = True
                break
            for b in range(a, C):
                bd = defaultdict(int)
                for v in conns0[a] + conns0[b]:
                    bd[v] += 1
                if len(bd) <= MAX_INPUTS and max(bd.values()) <= MAX_ENTRY:
                    count += 1
                    if len(mds) < 300:
                        mds.append(dict(bd))
        frac = (a / C) if stopped and C else 1.0
        est_count = count / max(frac * (2 - frac), 1e-9) if stopped else count     # pairs seen up to row a
        _, lbf = betti_engine(conns0)
        t1 = time.time()
        for bd in mds:
            lbf(bd)
        per = (time.time() - t1) / max(1, len(mds))
        row("toric_betti", per * max(1, len(mds)), f"per:{max(1, len(mds))}", est_count * scale0 ** 4, capped=stopped,
            note=f"two-sum multidegrees: {count} counted in {t1 - t0:.3g} s"
                 f"{' (enumeration stopped, estimated %.3g)' % est_count if stopped else ''}; scaled by (N/m)^4 if subsampled")
    step("toric", toric)



# ================================================================ driver
def done_tasks() -> set:
    path = OUT / "timing.csv"
    if not path.exists():
        return set()
    return {r["task_id"] for r in csv.DictReader(open(path)) if r["step"] == "end"}


def run(args: list) -> None:
    cap = CAP
    shard = (0, 1)
    if "--cap" in args:
        cap = float(args[args.index("--cap") + 1])
    if "--shard" in args:
        i, kk = args[args.index("--shard") + 1].split("/")
        shard = (int(i), int(kk))
    res = P.checks(log)
    if not all(r["pass"] for r in res):
        log("a known-answer check failed: nothing is measured")
        return
    todo = [t for j, (t, _) in enumerate(sample()) if j % shard[1] == shard[0]]
    done = done_tasks()
    log(f"=== run: {len(todo)} problems in this shard, {len([t for t in todo if t in done])} already measured, cap {cap} s")
    for t in todo:
        if t in done:
            continue
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, str(Path(__file__)), "one", t, str(cap)], timeout=CHILD_TIMEOUT)
            if r.returncode:
                log(f"{t}: child exited with code {r.returncode}")
        except subprocess.TimeoutExpired:
            log(f"{t}: stopped after {CHILD_TIMEOUT} s")
        log(f"{t}: {time.time() - t0:.0f} s")


def summary() -> None:
    """WHAT: summary.md: per measured problem, the projected core-hours of its full run and the peak memory; per type and
    in all, the projection over the problems each one represents (upper bounds)."""
    rows = list(csv.DictReader(open(OUT / "timing.csv")))
    dep = {r["task_id"]: r for r in csv.DictReader(open(OUT / "depths.csv"))} if (OUT / "depths.csv").exists() else {}
    reps = dict(sample())
    per = defaultdict(lambda: defaultdict(float))
    mem, capped, errors, meta = defaultdict(float), defaultdict(list), defaultdict(list), {}
    for r in rows:
        t = r["task_id"]
        meta[t] = (r["type"], r["group"], r["n"], r["N_train"])
        if r["projected_core_h"] not in ("", None):
            per[t][r["step"]] += float(r["projected_core_h"])
        mem[t] = max(mem[t], float(r["peak_rss_mb"] or 0))
        if r["capped"] == "True":
            capped[t].append(r["step"])
        if r["note"].startswith("ERROR"):
            errors[t].append(f"{r['step']}: {r['note']}")
    steps = sorted({s for t in per for s in per[t]})
    lines = ["# Timing of the circuit dataset (projected single-core hours, upper bounds)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} from timing.csv; {len(per)} problems measured.", ""]
    by_type = defaultdict(float)
    count_type = defaultdict(int)
    lines += ["| problem | type | n | N | represents | core-h, this problem | core-h, its problems | peak MB | capped steps |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(per, key=lambda x: (meta[x][0], x)):
        tot = sum(per[t].values())
        k = len(reps.get(t, [t]))
        by_type[meta[t][0]] += tot * k
        count_type[meta[t][0]] += k
        lines.append(f"| {t} | {meta[t][0]} | {meta[t][2]} | {meta[t][3]} | {k} | {tot:.3g} | {tot * k:.3g} | "
                     f"{mem[t]:.0f} | {', '.join(capped[t]) or '-'} |")
    lines += ["", "## By type", "", "| type | problems | core-h (upper bound) |", "|---|---|---|"]
    for ty in sorted(by_type):
        lines.append(f"| {ty} | {count_type[ty]} | {by_type[ty]:.3g} |")
    lines.append(f"| all | {sum(count_type.values())} | {sum(by_type.values()):.3g} |")
    lines += ["", "## Share of each step (all measured problems, weighted by what they represent)", "",
              "| step | core-h |", "|---|---|"]
    for s in steps:
        lines.append(f"| {s} | {sum(per[t].get(s, 0) * len(reps.get(t, [t])) for t in per):.3g} |")
    lines += ["", f"Largest peak memory: {max(mem.values()):.0f} MB.", ""]
    if dep:
        lines += ["## Depths (rule: QFIM rank saturation, 19 Nov)", "",
                  "| problem | k | dim g | Krylov dim | rank bound | ranks | L below / at / above |", "|---|---|---|---|---|---|---|"]
        for t, r in sorted(dep.items()):
            lines.append(f"| {t} | {r['k']} | {'' if r['dim_g_finished'] == 'True' else '>= '}{r['dim_g']} | "
                         f"{'' if r['krylov_finished'] == 'True' else '>= '}{r['krylov_dim']} | {r['rank_bound']} | "
                         f"{r['ranks']}{'' if r['ranks_finished'] == 'True' else ' (not finished)'} | "
                         f"{r['L_below']} / {r['L_at']} / {r['L_above']} |")
    if errors:
        lines += ["", "## Errors", ""] + [f"- {t}: {e}" for t in errors for e in errors[t]]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "checks":
        P.checks(log)
    elif cmd == "run":
        run(sys.argv[2:])
    elif cmd == "one":
        measure(sys.argv[2], float(sys.argv[3]))
    elif cmd == "summary":
        summary()
    elif cmd == "sample":
        for t, rep in sample():
            print(f"{t}  (represents {len(rep)})")
