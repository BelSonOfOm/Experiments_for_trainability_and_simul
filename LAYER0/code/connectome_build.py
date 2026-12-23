"""connectome_build.py — the Connectome of the periodic TFIM learner: layer 0 at the optimal radius merged with
layer 1, its three Zhou spectra and its toric ideal.

WHAT THIS FILE DOES (plan approved by Charbel, 9 Nov 2026, 18:00; decisions in LAYER0/LOG.md, 8-9 Nov)
  1. load_layers        layer 0: FGW matrix D, h, y of the TRAIN inputs (results/layer0_fgw/*.npz, 2 Nov);
                        layer 1: C_ZZ, C_X per input (results/layer1/commutators.csv, 9 Nov); same order checked;
  2. optimal_radius     intrinsic Čech filtration (layer0_build.intrinsic_cech, unchanged); events = every distinct
                        finite birth or death value in dimensions 0 and 1; r* = the smallest radius of the longest
                        finite interval between consecutive events (Charbel, 8 Nov 18:31-18:34);
  3. layer0_at_radius   the edges and triangles of that filtration with value <= r*;
  4. weights            three readings (Charbel, 9 Nov): multiplicity (layer 0: 1; layer 1: 2 L STEPS on {x_i},
                        2 STEPS on the loss/update connection); C_ZZ and C_X (layer 0: exp(-d^2/sigma^2), d = FGW
                        distance for an edge, Čech radius for a triangle, sigma = mean distance to the 6th nearest
                        neighbour, k = round(ln N + 1), von Luxburg 2007 §8; layer 1: C on {x_i}, the median of C on
                        the loss/update connection); then each layer's weights divided by their own median;
  5. spectra            Zhou's Laplacian (layer1_build.zhou_laplacian, unchanged) of the Connectome, per problem,
                        depth and reading;
  6. toric_ideal        multigraded toric ideal of the connections of two or more vertices (layer 0's edges and
                        triangles, the loss/update connection; the one-vertex connections left out, Charbel 9 Nov
                        16:22), by Macaulay2: number of minimal generators, their degrees, and Betti numbers when
                        the resolution finishes within the time limit.
KNOWN-ANSWER CHECKS (tolerance 1e-9): h of layer 0 and layer 1 identical, input by input; r* equal to the value
read from results/layer0_fgw/barcodes.csv; Zhou's Laplacian of a graph = 1/2 of networkx's normalised Laplacian;
exactly one zero eigenvalue in every spectrum (the Connectome is connected); the Macaulay2 pipeline on the 4-vertex
example of 9 Nov 16:19 gives e23*e41 - g and e12*e34 - g, Betti numbers (2, 1).
Run:  python3 connectome_build.py               checks, sizes and spectra (outputs in results/connectome/)
      python3 connectome_build.py toric TASK S  toric ideal of one problem, Macaulay2 stopped after S seconds
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layer0_build import intrinsic_cech                    # noqa: E402  (unchanged)
from layer0_concentration import tfim_task_ids              # noqa: E402  (unchanged)
from layer1_build import zhou_laplacian, write_csv          # noqa: E402  (unchanged)
from expA_circuits import STEPS, dla_dimension, depths      # noqa: E402  (unchanged)

RESULTS = HERE.parent / "results"
OUT = RESULTS / "connectome"
TOLERANCE = 1e-9
M2 = Path.home() / ".local/lib/python3.10/site-packages/sage_wheels/bin/M2"


# ---------------------------------------------------------------- 1. data
def load_layers(task: str) -> dict:
    """WHAT: D, h, y (layer 0) and C (N, 2) (layer 1) of one problem, inputs in the same order.
    CHECK: the h of the two layers are identical, input by input (else stop)."""
    z = np.load(RESULTS / "layer0_fgw" / (task.replace(":", "_") + ".npz"))
    rows = [r for r in csv.DictReader(open(RESULTS / "layer1" / "commutators.csv")) if r["task_id"] == task]
    rows.sort(key=lambda r: int(r["input"]))
    h1 = np.array([float(r["h"]) for r in rows])
    if len(h1) != len(z["h"]) or np.max(np.abs(h1 - z["h"])) > TOLERANCE:
        raise ValueError(f"{task}: the inputs of layer 0 and layer 1 do not match")
    C = np.array([[float(r["C_ZZ"]), float(r["C_X"])] for r in rows])
    n = int(rows[0]["n"])
    return {"task": task, "n": n, "window": rows[0]["window"], "D": z["D"], "h": z["h"], "y": z["y"], "C": C}


# ---------------------------------------------------------------- 2-3. layer 0 at r*
def optimal_radius(intervals: list) -> tuple:
    """WHAT: (r*, end of the interval, its length, next longest) from (birth, death) pairs of dimensions 0 and 1.
    HOW: events = distinct finite values; the longest gap between consecutive events; r* its left end."""
    ev = sorted({v for b, d in intervals for v in (b, d) if math.isfinite(v)})
    gaps = sorted(((ev[i + 1] - ev[i], ev[i], ev[i + 1]) for i in range(len(ev) - 1)), reverse=True)
    return gaps[0][1], gaps[0][2], gaps[0][0], gaps[1][0]


def layer0_at_radius(st, r: float) -> dict:
    """WHAT: edges {(a, b): value} and triangles {(a, b, c): value} with filtration value <= r."""
    edges, tris = {}, {}
    for simplex, value in st.get_filtration():
        if value <= r + 1e-12:
            if len(simplex) == 2:
                edges[tuple(simplex)] = value
            elif len(simplex) == 3:
                tris[tuple(simplex)] = value
    return {"edges": edges, "triangles": tris}


def barcode_radius(task: str) -> float:
    """WHAT: r* recomputed from results/layer0_fgw/barcodes.csv (the 2 Nov output), for the known-answer check."""
    rows = [r for r in csv.DictReader(open(RESULTS / "layer0_fgw" / "barcodes.csv")) if r["task_id"] == task]
    return optimal_radius([(float(r["birth"]), float(r["death"])) for r in rows])[0]


# ---------------------------------------------------------------- 4. weights
def sigma_knn(D: np.ndarray) -> float:
    """WHAT: mean over inputs of the distance to the k-th nearest neighbour, k = round(ln N + 1)."""
    k = round(math.log(len(D)) + 1)
    return float(np.mean(np.sort(D, axis=1)[:, k]))           # column 0 is the input itself (distance 0)


def connectome(d: dict, l0: dict, L: int) -> tuple:
    """WHAT: the connections of the Connectome and their three weight vectors, each layer divided by its median.
    ORDER: layer 0 edges, layer 0 triangles, layer 1 one-vertex connections, the loss/update connection."""
    N, D, C = len(d["h"]), d["D"], d["C"]
    sigma = sigma_knn(D)
    e_list, t_list = sorted(l0["edges"]), sorted(l0["triangles"])
    conns = ([{"vertices": e} for e in e_list] + [{"vertices": t} for t in t_list]
             + [{"vertices": (i,)} for i in range(N)] + [{"vertices": tuple(range(N))}])
    n0 = len(e_list) + len(t_list)
    gauss = np.array([math.exp(-D[a, b] ** 2 / sigma ** 2) for a, b in e_list]
                     + [math.exp(-l0["triangles"][t] ** 2 / sigma ** 2) for t in t_list])
    layer1 = {"multiplicity": np.append(np.full(N, 2.0 * L * STEPS), 2.0 * STEPS),
              "C_ZZ": np.append(C[:, 0], np.median(C[:, 0])),
              "C_X": np.append(C[:, 1], np.median(C[:, 1]))}
    layer0 = {"multiplicity": np.ones(n0), "C_ZZ": gauss, "C_X": gauss}
    weights = {k: np.concatenate([layer0[k] / np.median(layer0[k]), layer1[k] / np.median(layer1[k])])
               for k in layer1}
    return conns, weights, sigma


# ---------------------------------------------------------------- 6. toric ideal
def m2_script(N: int, hyperedges: list, timeout_res: int) -> str:
    """WHAT: a Macaulay2 script printing the minimal generators of the multigraded toric ideal of `hyperedges`
    (count and total degrees), then the Betti numbers if the resolution finishes."""
    xs = ",".join(f"x{i}" for i in range(N))
    degs = ",".join("{" + ",".join("1" if j == i else "0" for j in range(N)) + "}" for i in range(N))
    tdeg = ",".join("{" + ",".join("1" if j in e else "0" for j in range(N)) + "}" for e in hyperedges)
    ts = ",".join(f"t{k}" for k in range(len(hyperedges)))
    imgs = ",".join("*".join(f"x{v}" for v in e) for e in hyperedges)
    return (f"R = QQ[{xs}, Degrees=>{{{degs}}}];\nS = QQ[{ts}, Degrees=>{{{tdeg}}}];\n"
            f"f = map(R, S, {{{imgs}}});\nI = ker f;\nG = mingens I;\n"
            f'print("GENERATORS " | toString numcols G);\n'
            f'print("GENS " | toString G);\n'
            f'print("BETTI " | toString apply(1..(numgens S), i -> rank (res I)_i));\nexit 0\n')


def toric_ideal(N: int, hyperedges: list, seconds: int) -> dict:
    """WHAT: run the script with a time limit; parse GENERATORS, GENS, BETTI (BETTI absent if it timed out)."""
    path = OUT / "toric_tmp.m2"
    path.write_text(m2_script(N, hyperedges, seconds))
    t = time.time()
    try:
        out = subprocess.run([str(M2), "--script", str(path)], capture_output=True, text=True, timeout=seconds).stdout
        finished = True
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        finished = False
    res = {"seconds": round(time.time() - t, 1), "finished": finished}
    for line in out.splitlines():
        for key in ("GENERATORS", "GENS", "BETTI"):
            if line.startswith(key + " "):
                res[key] = line[len(key) + 1:]
    return res


# ---------------------------------------------------------------- checks
def check_zhou_graph() -> float:
    """Zhou on a graph (all hyperedges of size 2) = 1/2 networkx normalised Laplacian; random weighted graph."""
    rng = np.random.default_rng(0)
    G = nx.gnp_random_graph(12, 0.4, seed=1)
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    G = nx.convert_node_labels_to_integers(G)
    for a, b in G.edges:
        G[a][b]["weight"] = rng.uniform(0.5, 2.0)
    conns = [{"vertices": (a, b)} for a, b in G.edges]
    w = np.array([G[a][b]["weight"] for a, b in G.edges])
    Z = zhou_laplacian(G.number_of_nodes(), conns, w)
    Lnx = nx.normalized_laplacian_matrix(G, nodelist=range(G.number_of_nodes()), weight="weight").toarray()
    return float(np.max(np.abs(Z - 0.5 * Lnx)))


def check_toric() -> dict:
    """The 4-vertex example of 9 Nov 16:19: edges 01, 12, 23, 30, triangle 012, g on all four."""
    r = toric_ideal(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 1, 2), (0, 1, 2, 3)], 120)
    # t0 = e01, t1 = e12, t2 = e23, t3 = e30, t4 = triangle, t5 = g: expected t1*t3 - t5 and t0*t2 - t5
    gens = r.get("GENS", "").replace(" ", "")
    has = lambda a: f"{a}-t5" in gens or f"-{a}+t5" in gens or f"t5-{a}" in gens
    ok = r.get("GENERATORS") == "2" and has("t1*t3") and has("t0*t2") and r.get("BETTI", "").startswith("(2,1,0")
    return {**r, "pass": ok}


# ---------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "run.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"=== connectome_build.py {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")
    tasks = [t for t in tfim_task_ids() if ":TFIM-periodic:" in t]

    if len(sys.argv) > 1 and sys.argv[1] == "toric":
        task, seconds = sys.argv[2], int(sys.argv[3])
        d = load_layers(task)
        st = intrinsic_cech(d["D"])
        r = optimal_radius([iv for dim in (0, 1) for iv in st.persistence_intervals_in_dimension(dim)])[0]
        l0 = layer0_at_radius(st, r)
        hyper = sorted(l0["edges"]) + sorted(l0["triangles"]) + [tuple(range(len(d["h"])))]
        res = toric_ideal(len(d["h"]), hyper, seconds)
        row = {"task_id": task, "n": d["n"], "window": d["window"], "r_star": r, "edges": len(l0["edges"]),
               "triangles": len(l0["triangles"]), "variables": len(hyper), "seconds": res["seconds"],
               "finished": res["finished"], "generators": res.get("GENERATORS"), "betti": res.get("BETTI")}
        path = OUT / "toric.csv"
        old = [x for x in csv.DictReader(open(path))] if path.exists() else []
        write_csv(path, [x for x in old if x["task_id"] != task] + [row])
        if res.get("GENS"):
            (OUT / f"toric_generators_{task.replace(':', '_')}.txt").write_text(res["GENS"] + "\n")
        log(f"toric {row}")
        return

    checks = [{"check": "Zhou on a graph = 1/2 normalised Laplacian", "worst": check_zhou_graph()}]
    checks[-1]["pass"] = checks[-1]["worst"] <= TOLERANCE
    tc = check_toric()
    checks.append({"check": "toric pipeline, 4-vertex example", "worst": 0.0 if tc["pass"] else 1.0, "pass": tc["pass"]})
    log(f"checks: {checks}; toric example output {tc}")

    size_rows, spec_rows = [], []
    for task in tasks:
        d = load_layers(task)
        st = intrinsic_cech(d["D"])
        r, end, length, nxt = optimal_radius([iv for dim in (0, 1) for iv in st.persistence_intervals_in_dimension(dim)])
        r_bar = barcode_radius(task)
        checks.append({"check": f"{task}: r* = barcode value", "worst": abs(r - r_bar), "pass": abs(r - r_bar) <= TOLERANCE})
        l0 = layer0_at_radius(st, r)
        N = len(d["h"])
        size_rows.append({"task_id": task, "n": d["n"], "window": d["window"], "r_star": r, "interval_end": end,
                          "edges": len(l0["edges"]), "triangles": len(l0["triangles"]),
                          "isolated_inputs": N - len({v for e in l0["edges"] for v in e}),
                          "sigma": sigma_knn(d["D"])})
        for depth_name, L in depths(dla_dimension(d["n"])).items():
            conns, weights, _ = connectome(d, l0, L)
            for name, w in weights.items():
                ev = np.sort(np.linalg.eigvalsh(zhou_laplacian(N, conns, w)))
                zeros = int(np.sum(np.abs(ev) <= 1e-9))
                checks.append({"check": f"{task} L={L} {name}: one zero eigenvalue", "worst": float(abs(zeros - 1)),
                               "pass": zeros == 1})
                spec_rows.append({"task_id": task, "n": d["n"], "window": d["window"], "depth": depth_name, "L": L,
                                  "reading": name, "eigenvalues": " ".join(f"{v:.12g}" for v in ev)})
        log(f"{task}: r* = {r:.6f}, {len(l0['edges'])} edges, {len(l0['triangles'])} triangles")
    write_csv(OUT / "sizes.csv", size_rows)
    write_csv(OUT / "spectra.csv", spec_rows)
    write_csv(OUT / "known_answer_checks.csv", checks)
    failed = [c for c in checks if not c["pass"]]
    log(f"known-answer checks: {len(checks) - len(failed)} / {len(checks)} pass" + ("" if not failed else f"; FAILED {failed}"))


if __name__ == "__main__":
    main()
