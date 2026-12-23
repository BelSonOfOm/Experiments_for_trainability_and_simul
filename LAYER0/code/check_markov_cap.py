"""check_markov_cap.py: known-answer checks for the 4ti2 caps of toric_summaries.markov (21 Nov 2026).
A fake `markov` that writes a one-generator A.mar must come back finished with 1 generator; the same fake told to
allocate 5 GB must come back not finished under the 3 GB cap (MARKOV_MEM); the real 4ti2 on a 4-cycle must give the
single quadratic generator of the toric ideal of C4 (x12 x34 - x23 x14)."""
import os, stat, sys, tempfile
from pathlib import Path
import toric_summaries as T

fake = Path(tempfile.mkdtemp()) / "markov"
fake.write_text("#!/usr/bin/env python3\nimport sys, os\np = sys.argv[-1]\n"
                "if os.environ.get('FAKE_MODE') == 'hog':\n    x = bytearray(5 << 30)\n    sys.exit(0)\n"
                "open(p + '.mar', 'w').write('1 2\\n1 -1\\n')\n")
fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
real = T.MARKOV
ok = True
T.MARKOV = fake
r = T.markov(2, [(0,), (1,)], 10); good = r["finished"] and r["generators"] == 1
print(("PASS" if good else "FAIL"), " fake markov, normal run:", r); ok &= good
os.environ["FAKE_MODE"] = "hog"
r = T.markov(2, [(0,), (1,)], 10); good = not r["finished"]
print(("PASS" if good else "FAIL"), " fake markov allocating 5 GB is stopped by the 3 GB cap:", r); ok &= good
del os.environ["FAKE_MODE"]
T.MARKOV = real
r = T.markov(4, [(0, 1), (1, 2), (2, 3), (0, 3)], 60); good = r["finished"] and r["generators"] == 1 and r["degrees"] == "2-2:1"
print(("PASS" if good else "FAIL"), " real 4ti2 on the 4-cycle: one quadratic generator:", r); ok &= good
print("markov cap checks:", "all pass" if ok else "FAILED")
sys.exit(0 if ok else 1)
