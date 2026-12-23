"""export_dashboard.py — the dashboard's table (27 Nov 2026): one row per phase-1 problem, from eda_summary.py's problems.csv.

WHAT: reads results/eda_phase1_full/summary/problems.csv and writes results/eda_phase1_full/summary/dashboard_problems.json
as {rows, meta}. Columns kept: the description, the structure checks and the readings of READINGS_LOCKED.md. zc_gap is the
summed-weighting gap zc_gap_agg (Charbel, 26 Nov: equal to the 21 Nov zc_gap where one action reading exists); log g is the
standardised one (log_g_std); roughness_z is the locked roughness, the raw roughness is kept as a description; S_freq is
LAWS.md §6's version (27 Nov). below_eq_at marks the problems whose depth "below" equals "at" (audit, 26 Nov).
No training outcome is exported.
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
SRC = RES / "eda_phase1_full" / "summary" / "problems.csv"
OUT = RES / "eda_phase1_full" / "summary" / "dashboard_problems.json"
COLS = [("task", "task"), ("type", "type"), ("group", "group"), ("n", "n"), ("N", "N_train"), ("dim_g", "dim_g"),
        ("dim_g_finished", "g_finished"), ("toric_complete", "toric_complete"),
        ("identity_ok", "identity_ok"), ("floor_ok", "floor_ok"), ("sumDd_ok", "commutant_ok"),
        ("test1_spearman", "test1_spearman"), ("ragone_ratio", "ragone_ratio"),
        ("F_OLS", "F_OLS"), ("F_ball", "F_ball"), ("coherence_R", "coherence_R"), ("log_g_std", "log_g"),
        ("roughness_z", "roughness_z"), ("roughness", "roughness_raw"), ("zc_gap_agg", "zc_gap"),
        ("delta2", "delta2"), ("kappa2", "kappa2"), ("rho_fact", "rho_fact"), ("delta2_x_1m_rho", "delta2_x_1m_rho"),
        ("S_freq", "S_freq")]
TEXT = {"task", "type", "group"}
BOOL = {"dim_g_finished", "toric_complete", "identity_ok", "floor_ok", "sumDd_ok"}
INT = {"n", "N", "dim_g"}


def cell(c, v):
    if v in ("", "nan", "None", None):
        return None
    if c in TEXT:
        return v
    if c in BOOL:
        return v == "True"
    x = float(v)
    if not math.isfinite(x):
        return None
    return int(x) if c in INT else x


def main():
    below = set()
    for f in (RES / "phase1" / "rows").glob("*.json"):
        r = json.loads(f.read_text())
        dp = r.get("depths") or {}
        if dp.get("below") == dp.get("at"):
            below.add(r["task_id"])
    rows = []
    for r in csv.DictReader(SRC.open()):
        o = {new: cell(old, r.get(old)) for old, new in COLS}
        o["below_eq_at"] = o["task"] in below
        rows.append(o)
    rows.sort(key=lambda o: (o["type"], o["n"], o["task"]))
    meta = [{"label": "export_dashboard.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": "LAYER0/results/eda_phase1_full/summary/problems.csv (eda_summary.py), phase 1, 608 problems"}]
    OUT.write_text(json.dumps({"rows": rows, "meta": meta}))
    print(len(rows), "rows,", sum(o["below_eq_at"] for o in rows), "with below = at ->", OUT)


if __name__ == "__main__":
    main()
