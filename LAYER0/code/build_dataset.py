"""build_dataset.py — the final table of DALAS: one row per problem, phases I and II (12 Dec 2026).

WHAT. Joins every source and applies the family-level rules of LOG.md 11 Dec (item 7) and 12 Dec (trainability), as
written in READINGS_LOCKED.md (sections of 11 and 12 Dec):
  description   type, n, group (family), model (the task with its size removed), N, phase, seen (results/seen_96.txt),
                the baseline of 21 Nov (log dim g, mean g-purity of the states, Krylov dimension, QFIM rank, n, log N);
  dim g         results/dim_g/rows_final (exact or certified on 1 091 problems) and the modp rows from 03;
  readings      phase I: the pass, readings_fix, roughness_null, sfreq on the laptop (results/eda_phase1_full, ...);
                phase II: the same scripts' outputs under results/phase2_pptiNN/readings/; delta_2, kappa_2 from the exact
                scans (results/phase2_pptiNN/toric_phase1 and toric_phase2, and the complete scans the pass read);
                Φ from the rows (phase I: the retrained rows; phase II: the rows);
  targets       at depth "at" with the trained observable, from the 5-restart rows: best training loss, trainability
                (mean gap to the best restart), quantum-classical contrast (KRR test MSE minus the best restart's test loss);
  verdict       from verdict_inputs.py: exponential g (simulable = not exponential), barren plateau, trainable at 0.01,
                0.05, 0.10, beaten classical learners, sweet spot.
Rules. model = task with ":n=<k>" replaced by ":n=*". Growth per added qubit between the two largest sizes seen,
r = (X(n2)/X(n1))^(1/(n2 - n1)), X the median over the model's problems at that size; a model seen at one size is read
on its family (the row's group); a family seen at one size falls back on the per-problem structural test.
  g exponential: r >= 2 for dim g. Structural test: DIAGONAL, GRAPH never (permutation invariance, dim g <= C(n+3, 3));
                 COVARIANCE exponential unless free fermions (stored test) or abelian (dim g <= number of generators);
                 QUANTUM exponential when dim g exceeds every polynomial family at that n, max(C(n+3, 3), n(2n+1)).
  barren plateau: r <= 1/2 for mean_var_f (Gil-Fuster et al., Definition 2); structural fallback: g exponential.
  trainable(t) = no barren plateau and at least 3 of the 5 restarts within t Var(y) of the best (t = 0.01, 0.05, 0.10).
  a learner is beaten when the one-sided Diebold–Mariano–HLN p < 0.05; dequantized by learners when some named
  learner is not beaten (an undefined statistic counts as not beaten: the circuit is not shown to be better).
  sweet spot = trainable(0.05) and g exponential and every named learner beaten.
It prints coverage (how many problems carry each field) and the cross-checks of item 7, never a target or a label
count: those are read with Charbel at the EDA (11 Dec, item 13).
18 Dec 2026 (audit; LOG.md 18 Dec): targets from behaviour_vp (readout solved at every step), the contrast and the
Diebold-Mariano tests against the circuit tuned by 5-fold CV as kernel ridge is (readings/verdict_vp), kernel ridge with
its scaler inside the folds, Φ from phi_vp, the barren plateau read on the fixed observable's variance divided by
|O|_HS^2 / 2^n with the cut at 0.60 and the per-problem structural fallback, COVARIANCE from its rerun with rescaled
coefficients (results/phase2_pptiNN/audit_cov). Set AUDIT = False to rebuild the table of 14 Dec.
Usage (from LAYER0/code):  python3 build_dataset.py            -> results/final/dataset.csv, results/final/coverage.json
                           python3 build_dataset.py checks     known answers of the rules
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MACH = ["01", "02", "03", "04", "05"]
# 18 Dec (audit): 01 did not answer at the launch; its share ran on 02..05 in results/phase2/from01 there
# (audit_split01.sh), copied back as phase2_pptiNN/from01. Listed after "01" so that its rows replace 01's old ones.
MACH += [f"{m}/from01" for m in ("02", "03", "04", "05")]
OUT = RES / "final"
AUDIT = True                     # 18 Dec: the audit's table (False: the table of 14 Dec, from the same files as then)
BP_CUT = 0.60 if AUDIT else 0.5  # 18 Dec (Charbel): between Haar's 1/2 per qubit and degree 3's 0.73 at n ~ 10


def safe(t: str) -> str:
    return t.replace(":", "_").replace(" ", "_").replace("/", "_")


def model_of(t: str) -> str:
    return re.sub(r":n=\d+", ":n=*", t)


def jsonl(paths) -> dict:
    """task -> line; a line without an error is preferred over one with an error."""
    best = {}
    for p in paths:
        for l in open(p):
            if not l.strip():
                continue
            o = json.loads(l)
            bad = any(k in o for k in ("error", "log_g_error", "zc_error"))
            if o.get("task") is None:
                continue
            if o["task"] not in best or best[o["task"]][1] or not bad:
                best[o["task"]] = (o, bad)
    return {t: o for t, (o, _) in best.items()}


# ================================================================ the rules
def growth(points: dict) -> float | None:
    """points: size -> list of values; r = (X(n2)/X(n1))^(1/(n2-n1)) between the two largest sizes with a positive median."""
    med = {n: float(np.median(v)) for n, v in points.items() if len(v) and np.median(v) > 0}
    if len(med) < 2:
        return None
    n2, n1 = sorted(med)[-1], sorted(med)[-2]
    return (med[n2] / med[n1]) ** (1.0 / (n2 - n1))


def exp_structural(typ: str, n: int, dim: float | None, free_fermion, k: int | None) -> bool | None:
    if typ in ("DIAGONAL", "GRAPH"):
        return False
    if dim is None:
        return None
    if typ == "COVARIANCE":
        if free_fermion or (k is not None and dim <= k):
            return False
        return True
    return bool(dim > max(math.comb(n + 3, 3), n * (2 * n + 1)))


def hierarchical(df: pd.DataFrame, col: str, cut: float, above: bool, fallback: pd.Series) -> tuple:
    """per problem: the rule's verdict from the model's growth of col, else the family's, else fallback; and its source."""
    out, src = pd.Series(np.nan, index=df.index, dtype=object), pd.Series("", index=df.index)
    by_model = {m: g for m, g in df.groupby("model")}
    by_group = {m: g for m, g in df.groupby("group")}
    for i, row in df.iterrows():
        for level, g in (("model", by_model[row["model"]]), ("family", by_group[row["group"]])):
            pts = {}
            for n, x in zip(g["n"], g[col]):
                if x is not None and not (isinstance(x, float) and math.isnan(x)):
                    pts.setdefault(int(n), []).append(float(x))
            r = growth(pts)
            if r is not None:
                out[i] = bool(r >= cut) if above else bool(r <= cut)
                src[i] = f"{level} r={r:.3g}"
                break
        else:
            fb = fallback[i]
            out[i] = None if fb is None or (isinstance(fb, float) and math.isnan(fb)) else bool(fb)
            src[i] = "structural"
    return out, src


# ================================================================ assembling
def obs_norm2(gen_names: list) -> float | None:
    """|O|_HS^2 / 2^n for O = sum_a (1/k) G_a / m_a, the fixed observable, with G_a a sum of m_a distinct Pauli strings
    of coefficient 1 and no string shared by two generators: sum_a m_a (1/(k m_a))^2 = (1/k^2) sum_a 1/m_a.
    gen_names: the row's "generators", e.g. ["ZZ(3 terms)", "mixX(4 terms)"]."""
    if not gen_names:
        return None
    ms = [int(re.search(r"\((\d+) terms?\)", g).group(1)) for g in gen_names]
    k = len(ms)
    return sum(1.0 / m for m in ms) / k ** 2


def target_rows() -> dict:
    """task -> {base, tgt, phase, root, ...}: which row gives each problem's descriptors and targets (21 Dec: split out
    of load_rows, unchanged, so that fix_f64.py reads the same rows)."""
    rows = {}
    for f in glob.glob(str(RES / "phase1" / "rows" / "*.json")):           # phase I descriptors (merged, 25 Nov)
        r = json.load(open(f))
        rows[r["task_id"]] = {"base": r, "phase": 1}
    for m in MACH:                                                         # phase I targets: the retrained rows
        for f in glob.glob(str(RES / f"phase2_ppti{m}" / "phase1_retrain" / "rows" / "*.json")):
            r = json.load(open(f))
            if r.get("done") and r["task_id"] in rows:
                rows[r["task_id"]]["tgt"] = r
                rows[r["task_id"]]["root"] = RES / f"phase2_ppti{m}" / "phase1_retrain"
    for m in MACH:                                                         # phase II
        for f in glob.glob(str(RES / f"phase2_ppti{m}" / "rows" / "*.json")):
            r = json.load(open(f))
            if r.get("done"):
                o = rows.get(r["task_id"])                                # 18 Dec: never let a row the audit did not
                if AUDIT and o and o.get("phase") == 2 and o["base"].get("audit_vp_18dec") == "done" \
                        and r.get("audit_vp_18dec") != "done":           # rerun replace one it did
                    continue
                rows[r["task_id"]] = {"base": r, "tgt": r, "phase": 2, "machine": m, "root": RES / f"phase2_ppti{m}"}
    if AUDIT:                                                              # 18 Dec: COVARIANCE rerun, rescaled coefficients
        for m in MACH:
            for f in glob.glob(str(RES / f"phase2_ppti{m}" / "audit_cov" / "rows" / "*.json")):
                r = json.load(open(f))
                if r["task_id"] in rows and r["type"] == "COVARIANCE":
                    ph = rows[r["task_id"]]["phase"]
                    rows[r["task_id"]] = {"base": r, "tgt": r, "phase": ph, "machine": m, "audit_cov": True,
                                          "root": RES / f"phase2_ppti{m}" / "audit_cov"}
        for t in [t for t, e in rows.items() if e["base"]["type"] == "COVARIANCE" and not e.get("audit_cov")]:
            rows[t]["tgt"] = None                                          # not rerun yet: no target, no reading
    return rows


def load_rows() -> pd.DataFrame:
    rows = target_rows()
    seen = set(open(RES / "seen_96.txt").read().split("\n")) - {""}
    out = []
    for t, e in rows.items():
        b, g = e["base"], e.get("tgt")
        o = {"task": t, "type": b["type"], "n": b["n"], "group": b["group"], "model": model_of(t), "N": b["N_train"],
             "phase": e["phase"], "seen": t in seen, "k": len(b.get("generators") or []) or None,
             "free_fermion": b.get("free_fermion_generators"), "purity_mean": (g or b).get("purity_states_mean"),
             "krylov": (g or b).get("krylov_dim"), "qfim": (g or b).get("qfim_rank"), "audit_cov": bool(e.get("audit_cov")),
             "coef_scale": (g or {}).get("coef_scale")}
        o["retrained_5"] = False
        if g is not None and AUDIT and (g.get("status") or {}).get("behaviour_vp") == "ok":
            bh = g["behaviour_vp"]["trained|at"]
            fin = np.array([x["final_loss"] for x in bh["runs"]])
            o["retrained_5"] = len(fin) == 5
            o["t_best_loss"] = float(fin.min())
            o["t_trainability_gap"] = float(np.mean(fin - fin.min()))
            cmp_ = g["behaviour_vp"]["comparison"]
            o["t_contrast"] = float(g["classical_krr"]["test_mse"] - cmp_["test_loss"])
            o["cv_step"], o["cv_ridge"] = g["behaviour_vp"]["cv"]["step"], g["behaviour_vp"]["cv"]["ridge"]
            fx = g["behaviour"].get("fixed|at") or {}
            nrm = obs_norm2(g.get("generators"))
            o["mean_var_f"] = fx.get("mean_var_f") / nrm if fx.get("mean_var_f") is not None and nrm else None
            o["mean_var_f_fixed_raw"] = fx.get("mean_var_f")
            ph = g.get("phi_vp") or {}
            for key in ("phi_align", "phi_floor", "phi_logkappa", "phi_sf", "phi_sf_beta", "phi_align_se", "phi_floor_se",
                        "phi_logkappa_se", "phi_sf_se"):
                o[key] = ph.get(key)
            o["phi_done"] = (g.get("status") or {}).get("phi_vp") == "ok"
        elif g is not None and not AUDIT:
            bh = g["behaviour"]["trained|at"]
            fin = np.array([x["final_loss"] for x in bh["runs"]])
            kb = int(np.argmin(fin))
            o["retrained_5"] = len(fin) == 5
            o["t_best_loss"] = float(fin.min())
            o["t_trainability_gap"] = float(np.mean(fin - fin.min()))
            o["t_contrast"] = float(g["classical_krr"]["test_mse"] - bh["runs"][kb]["test_loss"])
            o["mean_var_f"] = bh.get("mean_var_f")
            ph = g.get("phi") or {}
            for key in ("phi_align", "phi_floor", "phi_logkappa", "phi_sf", "phi_sf_beta", "phi_align_se", "phi_floor_se",
                        "phi_logkappa_se", "phi_sf_se"):
                o[key] = ph.get(key)
            o["phi_done"] = (g.get("status") or {}).get("phi") == "ok"
        out.append(o)
    return pd.DataFrame(out)


def join_readings(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["F_OLS", "F_ball", "coherence_R", "roughness", "zc_gap", "rho_fact", "delta2", "kappa2", "test1_spearman",
            "floor_ok", "identity_ok"]
    eda = jsonl(glob.glob(str(RES / "eda_phase1_full" / "checks_*.jsonl"))
                + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / "eda" / "checks_*.jsonl"))])
    fix = jsonl(glob.glob(str(RES / "readings_fix" / "fix_*.jsonl"))
                + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / "readings_fix" / "fix_*.jsonl"))])
    rn = jsonl(glob.glob(str(RES / "roughness_null" / "rn_*.jsonl"))
               + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / "roughness_null" / "rn_*.jsonl"))])
    sf = jsonl(glob.glob(str(RES / "sfreq" / "sf_*.jsonl"))
               + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / "sfreq" / "sf_*.jsonl"))])
    vsub = "verdict_vp" if AUDIT else "verdict"
    vi = jsonl([p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / vsub / "vi_*.jsonl"))]
               + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "phase1_retrain" / "readings" / vsub / "vi_*.jsonl"))])
    tor = {}
    for m in MACH:
        for sub in ("toric_phase1", "toric_phase2"):
            for f in glob.glob(str(RES / f"phase2_ppti{m}" / sub / "*.json")):
                o = json.load(open(f))
                tor[Path(f).stem] = o
    if AUDIT:
        # 18 Dec: log g again after kernel ridge's new hyperparameters (readings_fix_vp); COVARIANCE: every reading from
        # its rerun only (its encoding changed), nothing from the old files
        fixv = jsonl([p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "readings" / "readings_fix_vp" / "fix_*.jsonl"))]
                     + [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "phase1_retrain" / "readings" / "readings_fix_vp" / "fix_*.jsonl"))])
        fix = {**fix, **fixv}
        ac = lambda sub, pat: [p for m in MACH for p in glob.glob(str(RES / f"phase2_ppti{m}" / "audit_cov" / "readings" / sub / pat))]
        cov = set(df.loc[df["type"] == "COVARIANCE", "task"])
        for dct, new_ in ((eda, jsonl(ac("eda", "checks_*.jsonl"))), (fix, jsonl(ac("readings_fix", "fix_*.jsonl"))),
                          (rn, jsonl(ac("roughness_null", "rn_*.jsonl"))), (sf, jsonl(ac("sfreq", "sf_*.jsonl"))),
                          (vi, jsonl(ac("verdict_vp", "vi_*.jsonl")))):
            for t in cov:
                dct.pop(t, None)
            dct.update({t: o for t, o in new_.items() if t in cov})
        for t in cov:
            tor.pop(safe(t), None)
        for m in MACH:
            for f in glob.glob(str(RES / f"phase2_ppti{m}" / "audit_cov" / "toric" / "*.json")):
                tor[Path(f).stem] = json.load(open(f))
    dg = {}
    for f in glob.glob(str(RES / "dim_g" / "rows_final" / "*.json")):
        o = json.load(open(f))
        dg[o["task"]] = o
    for f in glob.glob(str(RES / "phase2_ppti03" / "dim_g" / "rows_modp" / "*.json")):
        o = json.load(open(f))
        if o.get("finished"):
            dg[o["task"]] = o | {"status": "exact"}
    rec = []
    for t in df["task"]:
        e, x, r_, s_, v = eda.get(t, {}), fix.get(t, {}), rn.get(t, {}), sf.get(t, {}), vi.get(t, {})
        o = {"task": t}
        for c in cols:
            o[c] = e.get(c)
        o["log_g_std"], o["zc_gap_agg"] = x.get("log_g_std"), x.get("zc_gap_agg")
        o["roughness_z"], o["S_freq"] = r_.get("roughness_z"), s_.get("S_freq")
        if safe(t) in tor:                                         # the exact scans take precedence
            o["delta2"], o["kappa2"] = tor[safe(t)].get("delta_2"), tor[safe(t)].get("kappa_2")
        if o["delta2"] is not None and o["rho_fact"] is not None:
            o["delta2_x_1m_rho"] = o["delta2"] * (1 - o["rho_fact"])
        d = dg.get(t, {})
        o["dim_g"] = d.get("dim") if d.get("status") in ("exact", "certified") else None
        o["dim_g_status"] = d.get("status")
        for key in ("var_y", "close_001", "close_005", "close_010", "q_repro", "krr_repro", "lewis_repro", "q_test_mse",
                    "krr_test_mse", "lewis_test_mse"):
            o["v_" + key] = v.get(key)
        # 14 Dec: the circuit's tolerance is 1e-2 (it was trained and evaluated in single precision on the card; deep
        # QUANTUM circuits differ by 1e-4 to 3.4e-3 from the double-precision recomputation, which the Diebold-Mariano
        # test uses; the GPU validation of 2 Dec measured single-precision drifts up to 1.9e-3 on a final loss); a wrong
        # restart or wrong angles would differ by order one
        o["v_repro_ok"] = None if not v else (bool(v.get("repro_ok")) if AUDIT else
                                               bool(v.get("q_repro", 1) < 1e-2 and v.get("krr_repro", 1) < 1e-8
                                                    and v.get("lewis_repro", 0.0) < 1e-8))
        o["v_mean_var_f"] = v.get("mean_var_f")
        for lr in ("krr", "lewis"):
            dm = v.get(f"dm_{lr}")
            o[f"beats_{lr}"] = None if dm is None else bool(dm.get("beats"))
            o[f"dm_p_{lr}"] = None if dm is None else dm.get("p")
        o["has_lewis"] = "dm_lewis" in v
        rec.append(o)
    out = df.merge(pd.DataFrame(rec), on="task", how="left")
    out["log_dim_g"] = np.log(out["dim_g"].astype(float))
    out["log_N"] = np.log(out["N"].astype(float))
    return out


F64 = RES / "fix_f64"   # 21 Dec: double-precision recomputation (fix_f64.py); used wherever it exists


def apply_f64(df: pd.DataFrame) -> pd.DataFrame:
    """21 Dec (LOG.md): targets, verdict inputs and the floor from results/fix_f64 where a problem has them."""
    fx = jsonl(glob.glob(str(F64 / "**" / "fix_*.jsonl"), recursive=True))
    fx = {t: o for t, o in fx.items() if "error" not in o}
    df["f64"] = df["task"].isin(list(fx))
    for i in df.index[df["f64"]]:
        o = fx[df.at[i, "task"]]
        df.at[i, "t_best_loss"], df.at[i, "t_trainability_gap"] = o["best_loss_f64"], o["trainability_gap_f64"]
        df.at[i, "t_contrast"] = o["contrast_f64"]
        v = o["verdict_f64"]
        for key in ("var_y", "close_001", "close_005", "close_010", "q_repro", "krr_repro", "lewis_repro",
                    "q_test_mse", "krr_test_mse", "lewis_test_mse"):
            df.at[i, "v_" + key] = v.get(key)
        df.at[i, "v_repro_ok"] = bool(v.get("repro_ok"))
        for lr in ("krr", "lewis"):
            dm = v.get(f"dm_{lr}")
            df.at[i, f"beats_{lr}"] = None if dm is None else bool(dm.get("beats"))
            df.at[i, f"dm_p_{lr}"] = None if dm is None else dm.get("p")
        if "F_OLS_f64" in o:
            df.at[i, "F_OLS"], df.at[i, "F_ball"], df.at[i, "floor_ok"] = o["F_OLS_f64"], o["F_ball_f64"], o["floor_ok_f64"]
    # 22 Dec: the floor run apart on the PPTI (fix_f64.py floor), floor_*.jsonl
    fl = {t: o for t, o in jsonl(glob.glob(str(F64 / "**" / "floor_*.jsonl"), recursive=True)).items() if "error" not in o}
    df["floor_f64"] = df["task"].isin(list(fl)) | df["task"].map(lambda t: "F_OLS_f64" in fx.get(t, {}))
    for i in df.index[df["task"].isin(list(fl))]:
        o = fl[df.at[i, "task"]]
        df.at[i, "F_OLS"], df.at[i, "F_ball"], df.at[i, "floor_ok"] = o["F_OLS_f64"], o["F_ball_f64"], o["floor_ok_f64"]
    return df


def verdicts(df: pd.DataFrame) -> pd.DataFrame:
    fb_exp = pd.Series([exp_structural(t, n, None if pd.isna(d) else d, ff, k) for t, n, d, ff, k in
                        zip(df["type"], df["n"], df["dim_g"], df["free_fermion"], df["k"])], index=df.index)
    df["g_exponential"], df["g_exponential_src"] = hierarchical(df, "dim_g", 2.0, True, fb_exp)
    df["g_exponential_structural"] = fb_exp
    # 18 Dec (audit): the cut BP_CUT, and the fallback is the per-problem structural test, as READINGS_LOCKED.md says
    # ("exactly when its g is exponential by the per-problem tests"); before, the hierarchical g_exponential was used
    # (the same on the table of 14 Dec, since dim g and mean_var_f covered the same problems)
    df["barren_plateau"], df["barren_plateau_src"] = hierarchical(df, "mean_var_f", BP_CUT, False,
                                                                 fb_exp if AUDIT else df["g_exponential"])
    for t, key in ((0.01, "001"), (0.05, "005"), (0.10, "010")):
        ok = df["v_close_" + key].astype(float) >= 3
        df[f"trainable_{key}"] = np.where(df["barren_plateau"].isna() | df["v_close_" + key].isna(), None,
                                          (~df["barren_plateau"].fillna(True).astype(bool)) & ok)
    beaten = df["beats_krr"].fillna(False).astype(bool) & np.where(df["has_lewis"], df["beats_lewis"].fillna(False).astype(bool), True)
    df["dequantized_by_learner"] = np.where(df["beats_krr"].isna(), None, ~beaten)
    df["sweet_spot"] = np.where(df["trainable_005"].isna() | df["g_exponential"].isna() | df["dequantized_by_learner"].isna(),
                                None, df["trainable_005"].astype(object).fillna(False).astype(bool)
                                & df["g_exponential"].astype(object).fillna(False).astype(bool)
                                & ~df["dequantized_by_learner"].astype(object).fillna(True).astype(bool))
    return df


def coverage(df: pd.DataFrame) -> dict:
    """how many problems carry each field (never a value of a target or a label)."""
    cov = {"problems": int(len(df)), "by_phase": df["phase"].value_counts().to_dict()}
    for c in df.columns:
        if c in ("task", "type", "group", "model"):
            continue
        cov[c] = int(df[c].notna().sum())
    # cross-checks of item 7 (structure only)
    sym = df[df["type"].isin(["DIAGONAL", "GRAPH"])]
    cov["check_symmetric_never_exponential"] = int((sym["g_exponential"] == True).sum())          # must be 0  # noqa: E712
    cv = df[(df["type"] == "COVARIANCE") & df["g_exponential"].notna() & df["g_exponential_structural"].notna()]
    cov["check_covariance_growth_vs_structural_disagree"] = int((cv["g_exponential"] != cv["g_exponential_structural"]).sum())
    cov["repro_failures"] = int((df["v_repro_ok"] == False).sum())                                  # noqa: E712
    cov["phi_missing"] = int((df["phi_done"] != True).sum())                                        # noqa: E712
    return cov


def checks() -> bool:
    ok = True

    def add(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}")
    add("growth: 4^n gives r = 4", abs(growth({8: [4.0 ** 8], 10: [4.0 ** 10]}) - 4) < 1e-12)
    add("growth: n^3 at n = 9, 10 gives r < 2", growth({9: [729.0], 10: [1000.0]}) < 2)
    add("growth: one size only gives None", growth({10: [5.0, 6.0]}) is None)
    add("growth: variance 4^-n gives r = 1/4", abs(growth({6: [4.0 ** -6], 7: [4.0 ** -7]}) - 0.25) < 1e-12)
    add("structural: SAT never exponential", exp_structural("DIAGONAL", 11, 364, False, 4) is False)
    add("structural: free-fermion COVARIANCE not exponential", exp_structural("COVARIANCE", 8, 120, True, 10) is False)
    add("structural: QUANTUM su(2^n) exponential", exp_structural("QUANTUM", 6, 4 ** 6 - 1, False, 3) is True)
    df = pd.DataFrame({"model": ["a"] * 4 + ["b"], "group": ["G"] * 5, "n": [8, 8, 10, 10, 9],
                       "x": [4.0 ** 8, 4.0 ** 8, 4.0 ** 10, 4.0 ** 10, 4.0 ** 9]})
    v, s = hierarchical(df, "x", 2.0, True, pd.Series([None] * 5))
    add("hierarchy: model read when it has two sizes, family when it has one", s[0].startswith("model") and s[4].startswith("family") and all(v))
    return ok


def main() -> None:
    df = verdicts(apply_f64(join_readings(load_rows())))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dataset.csv", index=False)
    cov = coverage(df)
    (OUT / "coverage.json").write_text(json.dumps(cov, indent=1, default=str))
    print(json.dumps(cov, indent=1, default=str))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    main()
