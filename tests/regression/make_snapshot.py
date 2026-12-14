"""Record the regression snapshot with the code as it is now.

Usage (from the repository root, single-threaded, on curie):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tests/regression/make_snapshot.py

Writes tests/regression/snapshot.json (scalars) and snapshot.npz (final states).
Run it ONCE, before the rewrite; afterwards tests/test_regression.py compares.
"""

import json
import pathlib
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cases import CASES, key, run  # noqa: E402

HERE = pathlib.Path(__file__).parent


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=HERE).stdout.strip() or "unknown"
    scalars, states = {}, {}
    t_all = time.perf_counter()
    for case in CASES:
        t0 = time.perf_counter()
        out = run(case)
        k = key(case)
        states[k] = out.pop("state")
        scalars[k] = out
        print(f"{k:32s} cost {out['cost']:7d}  steps {out['steps']:6d}  "
              f"rej {out['rejections']:4d}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    import pyscf
    (HERE / "snapshot.json").write_text(json.dumps(
        dict(recorded_from=commit, pyscf=pyscf.__version__, numpy=np.__version__,
             cases=scalars), indent=1))
    np.savez_compressed(HERE / "snapshot.npz", **states)
    print(f"{len(CASES)} cases in {time.perf_counter() - t_all:.0f} s; snapshot written")


if __name__ == "__main__":
    main()
