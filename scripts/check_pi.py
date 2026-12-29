"""Optional comparison against the NumPy functions in the unravelsports 1.2.1 wheel."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pressing import calibration as core
from pressing.study import ROOT


def compare(tag, ref):
    cache = ROOT / "results/main/cache"
    tab = pd.read_csv(cache / f"{tag}_tab.csv.gz")
    with np.load(cache / f"{tag}.npz") as data:
        pos, vel, cv = (data[k].astype(float) for k in ("p0", "v0", "cv"))
    ball = None
    if tag == "sc":
        _, index = core.load("skillcorner")
        _, state = core.skillcorner_context(index)
        ball = tuple(a[tab.row.to_numpy()] for a in state)
    for role in ("implemented", "documented"):
        direct = np.empty(len(tab))
        for i in range(len(tab)):
            ap, av = np.zeros((1, 2)), cv[i:i+1]
            if ball is not None and all(np.isfinite(a[i]).all() for a in ball):
                ap, av = np.vstack((ap, ball[0][i])), np.vstack((av, ball[1][i]))
            dp, dv = pos[i:i+1], vel[i:i+1]
            args = (ap, dp, av, dv) if role == "implemented" else (dp, ap, dv, av)
            direct[i] = ref.time_to_intercept(*args, 0.7, 12.0).min()
        expected = ref.probability_to_intercept(direct, 0.45, 1.5)
        actual = core.pti(core.tti(pos[:, None], vel[:, None], cv, 0.7, 12.0, role, ball)[:, 0], 0.45, 1.5)
        cached = tab.p_default.to_numpy() if role == "implemented" else core.pti(tab.tti_doc.to_numpy(), 0.45, 1.5)
        print(tag, role, len(tab), "max absolute differences (float64, cached):",
              np.max(np.abs(actual - expected)), np.max(np.abs(cached - expected)))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(cached, expected, rtol=0, atol=3e-4)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if hashlib.sha256(path.read_bytes()).hexdigest() != "232948270c2e527c097c8bf25ec7ecd185538364488dba70c4df39ed59c68087":
        raise SystemExit("Expected unravel/soccer/models/utils.py from unravelsports 1.2.1")
    spec = importlib.util.spec_from_file_location("reference_pi", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    for dataset in ("sc", "dfl", "met"):
        compare(dataset, reference)
