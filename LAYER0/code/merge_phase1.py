"""merge_phase1.py — one folder with the final row, arrays and layer 0 of every phase-1 problem (25 Nov 2026).

WHAT: phase 1 (the 613 problems with n <= 8) was computed on three PPTI machines (LOG.md, 24 Nov): ppti-14-502-01 ran
every problem, with the old COVARIANCE circuits; ppti-14-502-02 and -03 redid the circuit-dependent steps of the 234
COVARIANCE problems with the per-term circuits. Their results were copied back to results/ppti_01, ppti_02, ppti_03.
RULE (CLUSTER_RUN.md, 24 Nov): a COVARIANCE problem comes from the redo machine that finished it (row flagged
redo_24nov and done); every other problem comes from ppti_01, or, if not there, from the earlier laptop and Hetzner
copies (results/dataset, hetzner_s2, hetzner_s1). A problem with no finished row anywhere is listed as missing.
OUTPUT: results/phase1/{rows,arrays,layer0}/ (copies) and results/phase1/manifest.csv (task, type, n, source, state).
Usage (from LAYER0/code):  python3 merge_phase1.py checks | plan | copy
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
DATA = HERE.parents[1] / "COURSEWORK" / "TME4" / "data_final"
REDO = [RES / "ppti_02", RES / "ppti_03"]
OTHER = [RES / "ppti_01", RES / "dataset", RES / "hetzner_s2" / "dataset", RES / "hetzner_s1" / "dataset",
         RES / "ppti_03"]  # last: the two H4 molecules rerun on ppti-14-502-03 (25 Nov) after the zero-commutator fix
OUT = RES / "phase1"


def safe(task: str) -> str:                       # dataset_run.safe, unchanged
    return task.replace(":", "_").replace(" ", "_").replace("/", "_")


def phase1_tasks() -> list:
    """(task, type, n) for every problem with n <= 8, in the run order of dataset_run.tasks()."""
    db = sqlite3.connect(DATA / "harvest.sqlite")
    try:
        return [(t, ty, int(n)) for t, n, ty in db.execute(
            "SELECT task_id, n_qubits, problem_type FROM task ORDER BY n_qubits, task_id") if int(n) <= 8]
    finally:
        db.close()


def row_of(folder: Path, task: str):
    p = folder / "rows" / f"{safe(task)}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def choose(task: str, ptype: str, redo=REDO, other=OTHER) -> tuple:
    """(source folder or None, state) by the rule in the docstring."""
    if ptype == "COVARIANCE":
        for f in redo:
            r = row_of(f, task)
            if r and r.get("redo_24nov") and r.get("done"):
                return f, "done (redo)"
        return None, "missing: COVARIANCE redo not finished"
    for f in other:
        r = row_of(f, task)
        if r and r.get("done"):
            return f, "done"
    return None, "missing: no finished row"


def plan() -> list:
    out = []
    for t, ty, n in phase1_tasks():
        src, state = choose(t, ty)
        out.append({"task_id": t, "type": ty, "n": n, "source": src.name if src else "", "state": state})
    return out


def copy(rows: list) -> None:
    for sub in ("rows", "arrays", "layer0"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    src_of = {f.name: f for f in REDO + OTHER}
    for r in rows:
        if not r["source"]:
            continue
        f = src_of[r["source"]]
        for sub, ext in (("rows", "json"), ("arrays", "npz"), ("layer0", "npz")):
            a = f / sub / f"{safe(r['task_id'])}.{ext}"
            b = OUT / sub / a.name
            if a.exists() and (not b.exists() or os.path.getmtime(a) != os.path.getmtime(b)
                               or os.path.getsize(a) != os.path.getsize(b)):
                shutil.copy2(a, b)
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checks() -> bool:
    """Known answers on fake folders: the rule picks the redo row for COVARIANCE and never for the other types."""
    import tempfile
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        r1, r2, o1 = tmp / "ppti_02", tmp / "ppti_03", tmp / "ppti_01"
        for f in (r1, r2, o1):
            (f / "rows").mkdir(parents=True)

        def put(f, task, **kw):
            (f / "rows" / f"{safe(task)}.json").write_text(json.dumps({"task_id": task, **kw}))
        put(o1, "C:a", done=True)                                   # old circuits, done on 01
        put(r1, "C:a", done=True)                                   # copied to 02, not redone there
        put(r2, "C:a", done=True, redo_24nov="x")                   # redone on 03
        put(o1, "C:b", done=True)
        put(r1, "C:b", done=False, redo_24nov="x")                  # redo started, not finished
        put(o1, "G:a", done=True)
        put(r1, "G:a", done=True, redo_24nov="x")                   # a redo row must never be taken for GRAPH
        put(o1, "G:b", done=False)
        cases = [(("C:a", "COVARIANCE"), "ppti_03"), (("C:b", "COVARIANCE"), None), (("G:a", "GRAPH"), "ppti_01"),
                 (("G:b", "GRAPH"), None)]
        for (t, ty), want in cases:
            src, state = choose(t, ty, [r1, r2], [o1])
            got = src.name if src else None
            ok &= got == want
            print(f"{'PASS' if got == want else 'FAIL'}  {t} {ty}: {got} ({state})")
    tasks = phase1_tasks()
    n_ok = len(tasks) == 613 and len({t for t, _, _ in tasks}) == 613
    cov = sum(ty == "COVARIANCE" for _, ty, _ in tasks)
    print(f"{'PASS' if n_ok and cov == 234 else 'FAIL'}  phase 1: {len(tasks)} problems, {cov} COVARIANCE (want 613, 234)")
    return ok and n_ok and cov == 234


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "checks":
        sys.exit(0 if checks() else 1)
    rows = plan()
    from collections import Counter
    print(Counter((r["type"], r["state"]) for r in rows))
    print(Counter(r["source"] for r in rows))
    if cmd == "copy":
        copy(rows)
        print("written:", OUT)
