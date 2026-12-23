"""patch_21dec.py — the three code changes of 21 Dec (fix_f64), applied to LAYER0/code in place, each once.
Usage: python3 patch_21dec.py LAYER0_CODE_DIR      (backups *.bak_2026-12-21 written first)"""
import shutil
import sys
from pathlib import Path

D = Path(sys.argv[1])


def patch(name, pairs):
    p = D / name
    s = p.read_text()
    bak = D / f"{name}.bak_2026-12-21"
    if not bak.exists():
        shutil.copy2(p, bak)
    for old, new in pairs:
        if new in s:
            continue
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)
    print("patched", name)


patch("law_bounds.py", [(
    "    keep = s > 1e-10 * s[0]\n",
    "    # 21 Dec 2026: numpy's machine-precision cut (matrix_rank, lstsq: max(N, d) eps s_max; Golub & Van Loan §5.4.1);\n"
    "    # the cut 1e-10 s_max dropped real directions where the labels lie (PhonemeSpectra n = 11, LOG.md 21 Dec)\n"
    "    keep = s > max(V.shape) * np.finfo(float).eps * s[0]\n")])

patch("verdict_inputs.py", [
    ("def one_vp(task: str) -> dict:\n", "def one_vp(task: str, override: dict | None = None) -> dict:\n"),
    ("    b = r[\"behaviour_vp\"][\"trained|at\"]\n    fin = np.array([x[\"final_loss\"] for x in b[\"runs\"]])\n    best = float(fin.min())\n    o = {\"task\": task, \"type\": r[\"type\"], \"n\": n, \"N\": len(tr), \"N_test\": len(te), \"var_y\": var_y, \"restarts\": len(fin),\n",
     "    b = r[\"behaviour_vp\"][\"trained|at\"]\n    fin = np.array([x[\"final_loss\"] for x in b[\"runs\"]])\n"
     "    if override is not None:                     # 21 Dec (fix_f64): the double-precision losses of the same restarts\n"
     "        fin = np.asarray(override[\"fin\"], float)\n"
     "    best = float(fin.min())\n    o = {\"task\": task, \"type\": r[\"type\"], \"n\": n, \"N\": len(tr), \"N_test\": len(te), \"var_y\": var_y, \"restarts\": len(fin),\n"),
    ("    o[\"q_repro\"] = float(np.max(np.abs(fq - fq2)))\n",
     "    o[\"q_repro\"] = float(np.max(np.abs(fq - fq2)))\n"
     "    if override is not None:                     # 21 Dec (fix_f64): predictions recomputed in double precision there\n"
     "        o[\"q_f32_minus_f64\"] = float(np.max(np.abs(fq - np.asarray(override[\"f_te\"], float))))\n"
     "        fq = np.asarray(override[\"f_te\"], float)\n"
     "        o[\"q_repro\"] = 0.0\n"),
])

patch("build_dataset.py", [
    ("def load_rows() -> pd.DataFrame:\n    rows = {}\n",
     "def target_rows() -> dict:\n"
     "    \"\"\"task -> {base, tgt, phase, root, ...}: which row gives each problem's descriptors and targets (21 Dec: split out\n"
     "    of load_rows, unchanged, so that fix_f64.py reads the same rows).\"\"\"\n    rows = {}\n"),
    ("            rows[t][\"tgt\"] = None                                          # not rerun yet: no target, no reading\n"
     "    seen = set(open(RES / \"seen_96.txt\").read().split(\"\\n\")) - {\"\"}\n",
     "            rows[t][\"tgt\"] = None                                          # not rerun yet: no target, no reading\n"
     "    return rows\n\n\n"
     "def load_rows() -> pd.DataFrame:\n    rows = target_rows()\n"
     "    seen = set(open(RES / \"seen_96.txt\").read().split(\"\\n\")) - {\"\"}\n"),
    ("def verdicts(df: pd.DataFrame) -> pd.DataFrame:\n",
     "F64 = RES / \"fix_f64\"   # 21 Dec: double-precision recomputation (fix_f64.py); used wherever it exists\n\n\n"
     "def apply_f64(df: pd.DataFrame) -> pd.DataFrame:\n"
     "    \"\"\"21 Dec (LOG.md): targets, verdict inputs and the floor from results/fix_f64 where a problem has them.\"\"\"\n"
     "    fx = jsonl(glob.glob(str(F64 / \"fix_*.jsonl\")))\n"
     "    fx = {t: o for t, o in fx.items() if \"error\" not in o}\n"
     "    df[\"f64\"] = df[\"task\"].isin(list(fx))\n"
     "    for i in df.index[df[\"f64\"]]:\n"
     "        o = fx[df.at[i, \"task\"]]\n"
     "        df.at[i, \"t_best_loss\"], df.at[i, \"t_trainability_gap\"] = o[\"best_loss_f64\"], o[\"trainability_gap_f64\"]\n"
     "        df.at[i, \"t_contrast\"] = o[\"contrast_f64\"]\n"
     "        v = o[\"verdict_f64\"]\n"
     "        for key in (\"var_y\", \"close_001\", \"close_005\", \"close_010\", \"q_repro\", \"krr_repro\", \"lewis_repro\",\n"
     "                    \"q_test_mse\", \"krr_test_mse\", \"lewis_test_mse\"):\n"
     "            df.at[i, \"v_\" + key] = v.get(key)\n"
     "        df.at[i, \"v_repro_ok\"] = bool(v.get(\"repro_ok\"))\n"
     "        for lr in (\"krr\", \"lewis\"):\n"
     "            dm = v.get(f\"dm_{lr}\")\n"
     "            df.at[i, f\"beats_{lr}\"] = None if dm is None else bool(dm.get(\"beats\"))\n"
     "            df.at[i, f\"dm_p_{lr}\"] = None if dm is None else dm.get(\"p\")\n"
     "        if \"F_OLS_f64\" in o:\n"
     "            df.at[i, \"F_OLS\"], df.at[i, \"F_ball\"], df.at[i, \"floor_ok\"] = o[\"F_OLS_f64\"], o[\"F_ball_f64\"], o[\"floor_ok_f64\"]\n"
     "    return df\n\n\n"
     "def verdicts(df: pd.DataFrame) -> pd.DataFrame:\n"),
    ("    df = verdicts(join_readings(load_rows()))\n",
     "    df = verdicts(apply_f64(join_readings(load_rows())))\n"),
])
