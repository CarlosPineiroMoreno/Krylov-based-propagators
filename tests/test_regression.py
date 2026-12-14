"""Every method gives what it gave before the modular rewrite.

The snapshot (tests/regression/snapshot.*) was recorded with the original code;
see tests/regression/cases.py.  Same cost, steps and rejections, and the same
final state to 1e-12.  Run single-threaded (OMP_NUM_THREADS=1).

Cases built through PySCF are compared only under the PySCF version the
snapshot was recorded with (on curie); elsewhere they are skipped.
"""

import json
import pathlib
import sys

import numpy as np
import pyscf
import pytest

HERE = pathlib.Path(__file__).parent / "regression"
sys.path.insert(0, str(HERE))
from cases import CASES, PYSCF_SYSTEMS, key, run  # noqa: E402

if not (HERE / "snapshot.json").exists():
    pytest.skip("no regression snapshot recorded", allow_module_level=True)

_RECORD = json.loads((HERE / "snapshot.json").read_text())
SNAP, SNAP_PYSCF = _RECORD["cases"], _RECORD.get("pyscf")
STATES = np.load(HERE / "snapshot.npz")


@pytest.mark.parametrize("case", CASES, ids=key)
def test_same_as_before_the_rewrite(case):
    if case[0] in PYSCF_SYSTEMS and pyscf.__version__ != SNAP_PYSCF:
        pytest.skip(f"snapshot recorded with PySCF {SNAP_PYSCF}, "
                    f"this is {pyscf.__version__}")
    k = key(case)
    out = run(case)
    want = SNAP[k]
    got = {f: out[f] for f in ("cost", "steps", "rejections")}
    assert got == want, f"{k}: {got} != {want}"
    gap = float(np.linalg.norm(out["state"] - STATES[k]))
    assert gap <= 1e-12, f"{k}: state differs by {gap:.2e}"
