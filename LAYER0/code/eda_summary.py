"""eda_summary.py — tables, figures and the per-problem table of the phase-1 EDA (25 Nov 2026).

WHAT: reads the per-problem lines written by eda_phase1.py (DALAS_EDA_PHASE1=1: results/eda_phase1_full/checks_*.jsonl)
and writes, in results/eda_phase1_full/summary/:
  problems.csv        one row per problem: description, structure checks, readings (the dashboard's table);
  t1_counts.csv       problems per type and n; how many with dim g finished, with a complete toric scan, with errors;
  t2_checks.csv       per type and n: identities, floor law and commutant check (passes / tested); test 1 (rank
                      correlation of layer-0 distance with the coupling cos(v_i, v_j), and connected minus unconnected
                      mean coupling); factorisation residual; the one-input variance ratio (measured / Ragone et al.);
  t3_readings.csv     per type and n, for every reading: count, median, first and third quartiles;
  t4_size.csv         within each type, the rank correlation of every reading with n and with log N_train (Spearman);
  t5_overlap.csv      rank correlations between readings over all problems (pairwise complete);
  fig_<reading>.png   one figure per reading: one panel per type, n on the x axis, one dot per problem, the median
                      marked; one hue (dataviz skill: past three categories, facet rather than colour).
No training outcome is read here; floor_ok is a pass/fail bug check (LOG.md, 23 Nov, plan of 16:34).
Usage:  python3 eda_summary.py [folder with checks_*.jsonl]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "results" / "eda_phase1_full"
TYPES = ["GRAPH", "COVARIANCE", "DIAGONAL", "QUANTUM"]
READINGS = ["F_OLS", "F_ball", "coherence_R", "log_g_std", "roughness", "roughness_z", "zc_gap", "zc_gap_agg", "delta2",
            "kappa2", "delta2_x_1m_rho", "S_freq"]
# 26 Nov: log_g_std and zc_gap_agg come from readings_fix.py (results/readings_fix). log_g_std replaces the pass's log_g,
# whose classical kernel was built on unstandardised inputs (LOG.md, 23 Nov evening). zc_gap_agg (several action
# readings, summed weighting, Gomez et al. 2013) waits for Charbel's OK before it is used in the report.
FIX = HERE.parent / "results" / "readings_fix"
RNULL = HERE.parent / "results" / "roughness_null"   # 26 Nov: roughness against random labels (READINGS_LOCKED.md)
SFREQ = HERE.parent / "results" / "sfreq"             # S_freq (READINGS_LOCKED.md; 27 Nov: LAWS.md §6's version, no data weighting)
DESCRIBE = ["task", "type", "group", "n", "N", "dim_g", "dim_g_finished", "n_action_readings", "r_star", "b0", "b1", "edges", "triangles",
            "krylov", "qfim", "commutant_dim", "free_fermion", "toric_complete", "quad_total"]
CHECKS = ["identity_ok", "floor_ok", "sumDd_ok", "test1_spearman", "test1_conn_minus_unconn", "rho_fact", "ragone_ratio",
          "glue_align_median", "glue_mantel_sig_frac"]
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"     # dataviz reference palette, slot 1 and inks


def load(folder: Path) -> pd.DataFrame:
    L = [json.loads(l) for f in sorted(folder.glob("checks_*.jsonl")) for l in f.open() if l.strip()]
    df = pd.DataFrame(L)
    for c in DESCRIBE + CHECKS + READINGS + ["error"]:
        if c not in df:
            df[c] = np.nan
    df["_err"] = df["error"].notna()             # 26 Nov: a retried task has an error line and a good line; keep the good one
    df = df.sort_values("_err", ascending=False, kind="stable").drop_duplicates("task", keep="last")
    df = df.drop(columns="_err")
    best = {}                                   # readings_fix lines, one per task, a line without error preferred
    for f in sorted(FIX.glob("fix_*.jsonl")):
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                bad = any(k in o for k in ("error", "log_g_error", "zc_error"))
                if o["task"] not in best or best[o["task"]][1] or not bad:
                    best[o["task"]] = (o, bad)
    if best:
        fx = pd.DataFrame([{"task": t, "log_g_std": o.get("log_g_std"), "zc_gap_agg": o.get("zc_gap_agg"),
                            "n_action_readings": o.get("n_action_readings")} for t, (o, _) in best.items()])
        df = df.drop(columns=[c for c in ("log_g_std", "zc_gap_agg", "n_action_readings") if c in df]).merge(fx, on="task", how="left")
    rn = {}
    for f in sorted(RNULL.glob("rn_*.jsonl")):
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                if "error" not in o:
                    rn[o["task"]] = o
    if rn:
        df = df.drop(columns=[c for c in ("roughness_z",) if c in df]).merge(
            pd.DataFrame([{"task": t, "roughness_z": o.get("roughness_z")} for t, o in rn.items()]), on="task", how="left")
    sf = {}
    for f in sorted(SFREQ.glob("sf_*.jsonl")):
        for l in f.open():
            if l.strip():
                o = json.loads(l)
                if "error" not in o:
                    sf[o["task"]] = o
    if sf:
        df = df.drop(columns=[c for c in ("S_freq",) if c in df]).merge(
            pd.DataFrame([{"task": t, "S_freq": o.get("S_freq")} for t, o in sf.items()]),
            on="task", how="left")
    return df


def q(x, p):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return float(np.quantile(x, p)) if len(x) else np.nan


def passes(x):
    x = x.dropna()
    return f"{int(x.astype(bool).sum())}/{len(x)}" if len(x) else ""


def tables(df: pd.DataFrame, out: Path) -> None:
    g = df.groupby(["type", "n"])
    t1 = g.agg(problems=("task", "size"),
               dim_g_finished=("dim_g_finished", lambda x: int((x == True).sum())),
               toric_complete=("toric_complete", lambda x: int((x == True).sum())),
               errors=("error", lambda x: int(x.notna().sum()))).reset_index()
    t1.to_csv(out / "t1_counts.csv", index=False)
    rows = []
    for (ty, n), d in g:
        rows.append({"type": ty, "n": n, "identities": passes(d["identity_ok"]), "floor_law": passes(d["floor_ok"]),
                     "commutant_sum_Dd": passes(d["sumDd_ok"]),
                     **{f"{c}_{s}": q(d[c], p) for c in ("test1_spearman", "test1_conn_minus_unconn", "rho_fact",
                                                          "ragone_ratio") for s, p in (("q1", .25), ("median", .5), ("q3", .75))}})
    pd.DataFrame(rows).to_csv(out / "t2_checks.csv", index=False)
    rows = []
    for (ty, n), d in g:
        for r in READINGS:
            x = pd.to_numeric(d[r], errors="coerce").dropna()
            rows.append({"type": ty, "n": n, "reading": r, "count": len(x), "q1": q(x, .25), "median": q(x, .5),
                         "q3": q(x, .75)})
    pd.DataFrame(rows).to_csv(out / "t3_readings.csv", index=False)
    rows = []
    for ty, d in df.groupby("type"):
        for r in READINGS:
            x = pd.to_numeric(d[r], errors="coerce")
            ok = x.notna()
            row = {"type": ty, "reading": r, "count": int(ok.sum())}
            for name, z in (("n", d["n"]), ("log_N", np.log(pd.to_numeric(d["N"], errors="coerce")))):
                if ok.sum() >= 5 and z[ok].nunique() > 1 and x[ok].nunique() > 1:
                    rho, p = spearmanr(x[ok], z[ok])
                    row[f"rho_{name}"], row[f"p_{name}"] = float(rho), float(p)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "t4_size.csv", index=False)
    R = df[READINGS].apply(pd.to_numeric, errors="coerce")
    R.corr(method="spearman", min_periods=5).to_csv(out / "t5_overlap.csv")


def figures(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    for r in READINGS:
        x = pd.to_numeric(df[r], errors="coerce")
        if x.notna().sum() == 0:
            continue
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
        for ax, ty in zip(axes, TYPES):
            d = df[(df["type"] == ty) & x.notna()]
            ns = sorted(df.loc[df["type"] == ty, "n"].dropna().unique())
            for k, nv in enumerate(ns):
                v = pd.to_numeric(d.loc[d["n"] == nv, r], errors="coerce").dropna().to_numpy()
                if len(v):
                    ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color=BLUE, alpha=0.55, linewidths=0)
                    ax.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, color=INK, lw=2, solid_capstyle="round")
            if d.empty:
                ax.text(0.5, 0.5, "no value", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=9)
            ax.set_xticks(range(len(ns)), [str(int(v)) for v in ns])
            ax.set_title(ty, fontsize=10, color=INK)
            ax.set_xlabel("qubits n", fontsize=9, color=INK2)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
        axes[0].set_ylabel(r, fontsize=9, color=INK2)
        fig.suptitle(f"{r} by type and size (one dot per problem, bar = median)", fontsize=10, color=INK, x=0.01,
                     ha="left")
        fig.tight_layout()
        fig.savefig(out / f"fig_{r}.png", dpi=150)
        plt.close(fig)


def checks() -> bool:
    """Known answers on a fake table: medians and pass counts by type and n, a perfect size correlation."""
    import tempfile
    fake = []
    for i in range(12):
        n = 4 + 2 * (i % 3)
        fake.append({"task": f"t{i}", "type": "DIAGONAL", "n": n, "N": 100 + i, "identity_ok": i != 0,
                     "floor_ok": True, "F_OLS": n / 10.0, "roughness": float(i)})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "checks_0of1.jsonl", "w") as f:
            for o in fake:
                f.write(json.dumps(o) + "\n")
        df = load(tmp)
        tables(df, tmp)
        t2 = pd.read_csv(tmp / "t2_checks.csv")
        t3 = pd.read_csv(tmp / "t3_readings.csv")
        t4 = pd.read_csv(tmp / "t4_size.csv")
        ok = t2.loc[t2["n"] == 4, "identities"].item() == "3/4"
        ok &= math.isclose(t3[(t3["n"] == 6) & (t3["reading"] == "F_OLS")]["median"].item(), 0.6)
        ok &= math.isclose(t4[t4["reading"] == "F_OLS"]["rho_n"].item(), 1.0)
        figures(df, tmp)
        ok &= (tmp / "fig_F_OLS.png").exists()
    print("eda_summary checks:", "ok" if ok else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    out = folder / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df = load(folder)
    df[[c for c in DESCRIBE + CHECKS + READINGS + ["error"] if c in df]].to_csv(out / "problems.csv", index=False)
    tables(df, out)
    figures(df, out)
    print(f"{len(df)} problems; written to {out}")
