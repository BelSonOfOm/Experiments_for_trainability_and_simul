"""confirmatory.py — the locked tests of READINGS_LOCKED.md, run once on results/final/dataset.csv (21 Dec 2026).

WHAT (in the order of READINGS_LOCKED.md, with its changes of 11, 12 and 18 Dec, and the fix of 21 Dec):
  check     floor law: every problem with floor_ok must pass; a failure stops the analysis (READINGS_LOCKED.md).
  H1        Spearman(F_OLS, best training loss) > 0, one-sided p < 0.05, problems where the basis of g finished;
            also per type, no threshold.
  H2        Spearman(roughness z, F_OLS) > 0, one-sided; problems without z left out and counted.
  H3        Spearman(log g, quantum-classical contrast) > 0, one-sided.
  H5        Spearman(S_freq, contrast) > 0, one-sided.
  zc_gap    the SAT test locked on 21 Nov 10:36: Spearman(zc_gap, best loss) > 0 on the held-out phase-I SAT problems
            (also per n); OLS baseline and baseline + zc_gap fitted on the seen SAT problems, compared on the held-out
            ones (mean squared error). The frozen models of 21 Nov were fitted on the old targets: refitted here on the
            same 96 seen problems with the current targets.
  H4        one data shared lasso across types (Gross & Tibshirani, CSDA 101, 226, 2016): each reading has a shared
            coefficient and a deviation per type, the type's columns divided by tau_k = (n_k/n)^(1/2); a missing reading
            is 0 after standardising, with an indicator column (Le Morvan et al., AISTATS 2020); the baseline of 21 Nov
            (type included) unpenalised, by partialling it out (Frisch-Waugh-Lovell, exact for a penalty on the readings
            only); lambda chosen inside each outer fold by GroupKFold on families (nested CV, Varma & Simon, BMC
            Bioinformatics 7, 91, 2006); outer folds leave one family out. Gain = pooled out-of-fold R^2 (baseline +
            readings) - R^2 (baseline). Null: the readings shuffled within each type, 100 times (Winkler et al.,
            NeuroImage 92, 381, 2014); p = (1 + #null >= gain) / (1 + 100); a gain counts at p < 0.05/3.
            On the problems where the basis of g finished.
  H4'       the same with the readings that need no g and the baseline without dim g and purity, on every problem.
  indep     H4 and H4' fitted on phase I, scored on phase II, nothing refitted; same null.
Targets: t_best_loss, t_trainability_gap, t_contrast (depth "at", trained observable).
Usage: python3 confirmatory.py DATASET.csv SEEN.txt OUTDIR [--perms 100] [--jobs 2] [--only KEY,KEY]
       python3 confirmatory.py checks
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, lasso_path
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TARGETS = {"best_loss": "t_best_loss", "trainability_gap": "t_trainability_gap", "contrast": "t_contrast"}
TYPES = ["COVARIANCE", "DIAGONAL", "GRAPH", "QUANTUM"]
READ_G = ["F_OLS", "F_ball", "coherence_R", "log_g_std", "rho_fact", "delta2_x_1m_rho"]        # need the basis of g
READ_NOG = ["roughness_z", "delta2", "kappa2", "zc_gap_agg", "phi_align", "phi_floor", "phi_logkappa", "phi_sf"]
READ_ALL = READ_G + READ_NOG + ["S_freq"]
BASE = ["log_dim_g", "purity_mean", "krylov", "qfim", "n", "log_N"]
BASE_NOG = ["krylov", "qfim", "n", "log_N"]
N_ALPHA = 30


def spear(x, y):
    m = x.notna() & y.notna()
    if m.sum() < 4:
        return {"N": int(m.sum()), "rho": None, "p_one_sided": None}
    r = spearmanr(x[m], y[m])
    p1 = r.pvalue / 2 if r.statistic > 0 else 1 - r.pvalue / 2
    return {"N": int(m.sum()), "rho": float(r.statistic), "p_one_sided": float(p1), "passes_p<0.05": bool(p1 < 0.05)}


def _std(a: pd.DataFrame, b: pd.DataFrame):
    mu, sd = a.mean(), a.std()
    sd = sd.where(sd > 0, 1.0)
    return (a - mu) / sd, (b - mu) / sd


def blocks(tr, te, base, reads, R_tr, R_te):
    """B: intercept, standardised baseline, type dummies. X: readings shared + per-type deviations + indicators."""
    Btr, Bte = _std(tr[base].astype(float), te[base].astype(float))
    cols_tr, cols_te = [np.ones((len(tr), 1)), Btr.fillna(0.0).values], [np.ones((len(te), 1)), Bte.fillna(0.0).values]
    for t in TYPES[1:]:
        cols_tr.append((tr["type"] == t).values[:, None] * 1.0)
        cols_te.append((te["type"] == t).values[:, None] * 1.0)
    B_tr, B_te = np.hstack(cols_tr), np.hstack(cols_te)
    Itr, Ite = R_tr.isna().astype(float), R_te.isna().astype(float)
    keep = [c for c in reads if Itr[c].std() > 0]
    Ztr, Zte = _std(R_tr, R_te)
    Xr_tr = np.hstack([Ztr.fillna(0.0).values, Itr[keep].values])
    Xr_te = np.hstack([Zte.fillna(0.0).values, Ite[keep].values])
    xs_tr, xs_te = [Xr_tr], [Xr_te]
    for t in TYPES:
        nk = int((tr["type"] == t).sum())
        if nk == 0:
            continue
        tau = (nk / len(tr)) ** 0.5
        xs_tr.append(Xr_tr * (tr["type"] == t).values[:, None] / tau)
        xs_te.append(Xr_te * (te["type"] == t).values[:, None] / tau)
    return B_tr, B_te, np.hstack(xs_tr), np.hstack(xs_te)


def _partial(B, X, y):
    beta = np.linalg.lstsq(B, y, rcond=None)[0]
    G = np.linalg.lstsq(B, X, rcond=None)[0]
    return beta, G, X - B @ G, y - B @ beta


def _path_pred(B_tr, X_tr, y_tr, B_te, X_te, alphas):
    beta, G, Xr, yr = _partial(B_tr, X_tr, y_tr)
    _, coefs, _ = lasso_path(Xr, yr, alphas=alphas, max_iter=5000, tol=1e-4)
    return (B_te @ beta)[:, None] + (X_te - B_te @ G) @ coefs        # (n_te, n_alpha)


def fit_predict(tr, te, ycol, base, reads, R_tr, R_te):
    """baseline-only and baseline + lasso predictions for te."""
    B_tr, B_te, X_tr, X_te = blocks(tr, te, base, reads, R_tr, R_te)
    y = tr[ycol].values.astype(float)
    pb = B_te @ np.linalg.lstsq(B_tr, y, rcond=None)[0]
    _, _, Xr, yr = _partial(B_tr, X_tr, y)
    amax = np.max(np.abs(Xr.T @ yr)) / len(yr)
    if amax <= 0:
        return pb, pb
    alphas = amax * np.logspace(0, -3, N_ALPHA)
    groups = tr["group"].values
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    err = np.zeros(N_ALPHA)
    for i, j in cv.split(X_tr, y, groups):                     # inner CV on families, baseline partialled out per fold
        P = _path_pred(B_tr[i], X_tr[i], y[i], B_tr[j], X_tr[j], alphas)
        err += ((P - y[j][:, None]) ** 2).sum(0)
    a = alphas[int(np.argmin(err))]
    beta, G, Xr, yr = _partial(B_tr, X_tr, y)
    c = Lasso(alpha=a, fit_intercept=False, max_iter=20000, tol=1e-6).fit(Xr, yr).coef_
    return pb, B_te @ beta + (X_te - B_te @ G) @ c


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def lofo_gain(df, ycol, base, reads, R=None):
    R = df[reads].astype(float) if R is None else R
    y = df[ycol].values.astype(float)
    pb, pr = np.zeros(len(df)), np.zeros(len(df))
    for g in df["group"].unique():
        te = (df["group"] == g).values
        pb[te], pr[te] = fit_predict(df[~te], df[te], ycol, base, reads, R[~te], R[te])
    return r2(y, pr) - r2(y, pb), r2(y, pb), r2(y, pr)


def indep_gain(df, ycol, base, reads, R=None):
    R = df[reads].astype(float) if R is None else R
    tr, te = (df["phase"] == 1).values, (df["phase"] == 2).values
    y = df.loc[te, ycol].values.astype(float)
    pb, pr = fit_predict(df[tr], df[te], ycol, base, reads, R[tr], R[te])
    return r2(y, pr) - r2(y, pb), r2(y, pb), r2(y, pr)


def shuffled(df, reads, seed):
    rng = np.random.default_rng(seed)
    R = df[reads].astype(float).copy()
    for t in TYPES:
        idx = np.flatnonzero((df["type"] == t).values)
        R.iloc[idx] = R.iloc[rng.permutation(idx)].values
    return R


def perm_test(fn, df, ycol, base, reads, perms, jobs):
    obs = fn(df, ycol, base, reads)
    null = Parallel(n_jobs=jobs)(delayed(fn)(df, ycol, base, reads, shuffled(df, reads, s)) for s in range(perms))
    null = np.array([x[0] for x in null])
    p = (1 + int(np.sum(null >= obs[0]))) / (1 + perms)
    return {"N": len(df), "families": int(df["group"].nunique()), "gain_R2": obs[0], "R2_baseline": obs[1],
            "R2_with_readings": obs[2], "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
            "perms": perms, "p_perm": float(p), "passes_p<0.05/3": bool(p < 0.05 / 3)}


def checks() -> bool:
    """known answers: the partialled-out lasso equals an unpenalised baseline; a planted reading is found; the null
    of pure-noise readings gives no gain."""
    rng = np.random.default_rng(0)
    ok = True
    n = 400
    df = pd.DataFrame({"type": rng.choice(TYPES, n), "group": rng.choice([f"f{i}" for i in range(12)], n),
                       "phase": rng.choice([1, 2], n)})
    for c in BASE_NOG:
        df[c] = rng.normal(size=n)
    for c in READ_NOG:
        df[c] = rng.normal(size=n)
    df.loc[rng.random(n) < 0.2, "delta2"] = np.nan
    df["y_plant"] = 2 * df["krylov"] + 1.5 * df["phi_align"] + 0.3 * rng.normal(size=n)
    df["y_noise"] = 2 * df["krylov"] + 0.3 * rng.normal(size=n)
    g1 = lofo_gain(df, "y_plant", BASE_NOG, READ_NOG)
    good = g1[0] > 0.2
    print(f"planted reading found: gain {g1[0]:.3f}", "PASS" if good else "FAIL")
    ok &= good
    g0 = lofo_gain(df, "y_noise", BASE_NOG, READ_NOG)
    good = abs(g0[0]) < 0.02 and g0[1] > 0.9
    print(f"noise readings: gain {g0[0]:.4f}, baseline R2 {g0[1]:.3f}", "PASS" if good else "FAIL")
    ok &= good
    # FWL: with a huge alpha the lasso prediction equals the baseline OLS prediction
    tr, te = df.iloc[:300], df.iloc[300:]
    B_tr, B_te, X_tr, X_te = blocks(tr, te, BASE_NOG, READ_NOG, tr[READ_NOG], te[READ_NOG])
    y = tr["y_plant"].values
    beta, G, Xr, yr = _partial(B_tr, X_tr, y)
    c = Lasso(alpha=1e6, fit_intercept=False).fit(Xr, yr).coef_
    good = np.allclose(B_te @ beta + (X_te - B_te @ G) @ c, B_te @ np.linalg.lstsq(B_tr, y, rcond=None)[0])
    print("large lambda gives the baseline exactly:", "PASS" if good else "FAIL")
    ok &= good
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


def main():
    if sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    ds, seenf, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    perms = int(sys.argv[sys.argv.index("--perms") + 1]) if "--perms" in sys.argv else 100
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)
    resf = out / "confirmatory_results.json"
    res = json.loads(resf.read_text()) if resf.exists() else {}
    d = pd.read_csv(ds)
    if "--exclude" in sys.argv:          # 22 Dec: problems numerically unresolved (LOG.md 22 Dec, Charbel 15:32)
        ex = set(Path(sys.argv[sys.argv.index("--exclude") + 1]).read_text().split("\n")) - {""}
        res["excluded"] = sorted(ex & set(d["task"]))
        d = d[~d["task"].isin(ex)].reset_index(drop=True)
    res.update({"dataset": ds, "N": len(d)})
    fails = d[d["floor_ok"] == False]                                   # noqa: E712
    res["floor_check"] = {"checked": int(d["floor_ok"].notna().sum()), "failures": int(len(fails)),
                          "failed_tasks": fails["task"].tolist()}
    if len(fails):
        resf.write_text(json.dumps(res, indent=1, default=str))
        sys.exit("floor check failed: the analysis stops (READINGS_LOCKED.md)")
    seen = set(Path(seenf).read_text().split("\n")) - {""}
    g = d[d["F_OLS"].notna()]
    if only is None or "spearman" in only:
        res["H1"] = spear(g["F_OLS"], g["t_best_loss"]) | {"by_type": {t: spear(s["F_OLS"], s["t_best_loss"])
                                                                       for t, s in g.groupby("type")}}
        res["H2"] = spear(g["roughness_z"], g["F_OLS"]) | {"left_out_no_z": int(g["roughness_z"].isna().sum())}
        res["H3"] = spear(d["log_g_std"], d["t_contrast"])
        res["H5"] = spear(d["S_freq"], d["t_contrast"])
        sat = d[(d["type"] == "DIAGONAL") & d["group"].str.startswith("SAT") & d["zc_gap"].notna()]
        held = sat[(sat["phase"] == 1) & ~sat["task"].isin(seen)]
        fit = sat[sat["task"].isin(seen)]
        zb = [c for c in ["log_dim_g", "krylov", "qfim", "n", "log_N"] if fit[c].notna().all() and held[c].notna().all()]
        zr = {"held_out": spear(held["zc_gap"], held["t_best_loss"]),
              "by_n": {int(k): spear(s["zc_gap"], s["t_best_loss"]) for k, s in held.groupby("n")},
              "fit_N": len(fit), "held_N": len(held), "baseline_cols": zb}
        if len(fit) > len(zb) + 3:
            def ols_mse(cols):
                mu, sd = fit[cols].mean(), fit[cols].std().replace(0, 1)
                A = np.column_stack([np.ones(len(fit)), ((fit[cols] - mu) / sd).values])
                Ah = np.column_stack([np.ones(len(held)), ((held[cols] - mu) / sd).values])
                b = np.linalg.lstsq(A, fit["t_best_loss"].values, rcond=None)[0]
                return float(np.mean((Ah @ b - held["t_best_loss"].values) ** 2))
            zr["mse_baseline"], zr["mse_with_zc_gap"] = ols_mse(zb), ols_mse(zb + ["zc_gap"])
            zr["passes"] = bool(zr["held_out"].get("p_one_sided") is not None and zr["held_out"]["p_one_sided"] < 0.05
                                and zr["mse_with_zc_gap"] < zr["mse_baseline"])
        res["zc_gap_SAT"] = zr
        resf.write_text(json.dumps(res, indent=1, default=str))
        print("spearman tests written", flush=True)
    for name, df, base, reads in (("H4", g.reset_index(drop=True), BASE, READ_ALL),
                                  ("H4prime", d.reset_index(drop=True), BASE_NOG, READ_NOG)):
        for tname, ycol in TARGETS.items():
            for kind, fn in (("lofo", lofo_gain), ("indep", indep_gain)):
                key = f"{name}_{kind}_{tname}"
                if only is not None and key not in only and name not in only:
                    continue
                if key in res:
                    continue
                res[key] = perm_test(fn, df, ycol, base, reads, perms, jobs)
                print(key, json.dumps(res[key]), flush=True)
                resf.write_text(json.dumps(res, indent=1, default=str))
    resf.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
