"""eda_selection.py — EDA step 1 (22 Dec 2026, exploratory, after the locked tests): which readings the H4 / H4' lasso
picks, fold by fold. Stability of a lasso selection read as the share of resamplings in which each variable is chosen
(Meinshausen & Buhlmann, J. R. Stat. Soc. B 72, 417, 2010); the resamplings here are the leave-one-family-out folds of
the locked test itself, so the model is exactly the one H4 scored.

WHAT. For H4 (problems where the basis of g finished) and H4' (every problem), for each target, refit
confirmatory.fit_predict's model in every leave-one-family-out fold and record, for every reading, whether its shared
coefficient is nonzero and its sign, and whether each type's deviation is nonzero. Readings are standardised inside the
fold, so a coefficient's sign is the direction of its effect on the target with the baseline held fixed.
OUT  selection.csv: test, target, reading, folds, share_shared (share of folds with a nonzero shared coefficient),
     mean_sign_shared (mean sign over those folds), share_dev_<TYPE> (share of folds with a nonzero deviation for TYPE).
Known answers, fixed before the code was written: a planted reading (y = 2 krylov + 1.5 phi_align + noise) is chosen in
every fold with sign +1, and pure-noise readings in at most a fifth of the folds on average; the same check with the
planted reading shuffled across problems must fail (chosen in fewer than half the folds).
Usage: python3 eda_selection.py DATASET.csv EXCLUDE.txt OUT.csv  |  python3 eda_selection.py checks
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold

import confirmatory as C


def fold_coefs(tr, ycol, base, reads):
    """the coefficients of the H4 model fitted on tr (lambda by the same inner GroupKFold), and the column names."""
    R = tr[reads].astype(float)
    B, _, X, _ = C.blocks(tr, tr.iloc[:1], base, reads, R, R.iloc[:1])
    y = tr[ycol].values.astype(float)
    _, _, Xr, yr = C._partial(B, X, y)
    amax = np.max(np.abs(Xr.T @ yr)) / len(yr)
    keep = [c for c in reads if R[c].isna().astype(float).std() > 0]
    names = list(reads) + [f"isnan:{c}" for c in keep]
    cols = [("shared", c) for c in names] + [(t, c) for t in C.TYPES if (tr["type"] == t).any() for c in names]
    if amax <= 0:
        return np.zeros(X.shape[1]), cols
    alphas = amax * np.logspace(0, -3, C.N_ALPHA)
    groups = tr["group"].values
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    err = np.zeros(C.N_ALPHA)
    for i, j in cv.split(X, y, groups):
        P = C._path_pred(B[i], X[i], y[i], B[j], X[j], alphas)
        err += ((P - y[j][:, None]) ** 2).sum(0)
    a = alphas[int(np.argmin(err))]
    _, _, Xr, yr = C._partial(B, X, y)
    return Lasso(alpha=a, fit_intercept=False, max_iter=20000, tol=1e-6).fit(Xr, yr).coef_, cols


def selection(df, ycol, base, reads):
    rec = {}
    fams = df["group"].unique()
    for g in fams:
        coef, cols = fold_coefs(df[df["group"] != g], ycol, base, reads)
        for (where, name), c in zip(cols, coef):
            rec.setdefault((where, name), []).append(c)
    rows = []
    for name in [n for w, n in rec if w == "shared"]:
        c = np.array(rec[("shared", name)])
        nz = c != 0
        o = {"reading": name, "folds": len(fams), "share_shared": float(nz.mean()),
             "mean_sign_shared": float(np.sign(c[nz]).mean()) if nz.any() else np.nan}
        for t in C.TYPES:
            if (t, name) in rec:
                o[f"share_dev_{t}"] = float((np.array(rec[(t, name)]) != 0).mean())
        rows.append(o)
    return pd.DataFrame(rows)


def checks() -> bool:
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"type": rng.choice(C.TYPES, n), "group": rng.choice([f"f{i}" for i in range(12)], n)})
    for c in C.BASE_NOG + C.READ_NOG:
        df[c] = rng.normal(size=n)
    df["y"] = 2 * df["krylov"] + 1.5 * df["phi_align"] + 0.3 * rng.normal(size=n)
    s = selection(df, "y", C.BASE_NOG, C.READ_NOG).set_index("reading")
    noise = s.loc[[c for c in C.READ_NOG if c != "phi_align"], "share_shared"].mean()
    ok1 = s.loc["phi_align", "share_shared"] == 1.0 and s.loc["phi_align", "mean_sign_shared"] == 1.0 and noise <= 0.2
    print(f"planted reading: share {s.loc['phi_align', 'share_shared']:.2f}, sign {s.loc['phi_align', 'mean_sign_shared']:+.2f};"
          f" noise readings mean share {noise:.2f}:", "PASS" if ok1 else "FAIL")
    df["phi_align"] = rng.permutation(df["phi_align"].values)              # broken on purpose: must FAIL the test above
    s2 = selection(df, "y", C.BASE_NOG, C.READ_NOG).set_index("reading")
    ok2 = s2.loc["phi_align", "share_shared"] < 0.5
    print(f"planted reading shuffled: share {s2.loc['phi_align', 'share_shared']:.2f} (must be < 0.5):", "PASS" if ok2 else "FAIL")
    print("ALL PASS" if ok1 and ok2 else "SOME FAIL")
    return ok1 and ok2


def main():
    if sys.argv[1] == "checks":
        sys.exit(0 if checks() else 1)
    d = pd.read_csv(sys.argv[1])
    ex = set(Path(sys.argv[2]).read_text().split("\n")) - {""}
    d = d[~d["task"].isin(ex)].reset_index(drop=True)
    g = d[d["F_OLS"].notna()].reset_index(drop=True)
    out = []
    for test, df, base, reads in (("H4", g, C.BASE, C.READ_ALL), ("H4prime", d, C.BASE_NOG, C.READ_NOG)):
        for tname, ycol in C.TARGETS.items():
            s = selection(df, ycol, base, reads)
            s.insert(0, "target", tname)
            s.insert(0, "test", test)
            out.append(s)
            print(test, tname, "done", flush=True)
    pd.concat(out).to_csv(sys.argv[3], index=False)
    print("written", sys.argv[3], "(not read)")


if __name__ == "__main__":
    main()
