"""Phase 4: a small end-to-end run of compare.py (writes into a temporary folder)."""

import json

import matplotlib

matplotlib.use("Agg")  # never open plot windows during tests

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from compare import convergence_study, run_comparison  # noqa: E402
from unitary_pde import pdes  # noqa: E402


def test_run_comparison_advection(tmp_path):
    out = run_comparison(pdes.advection(), n_qubits=5, times=np.linspace(0, 1, 3), dt=0.01, out_dir=tmp_path)
    m = out["metrics"]
    assert m["C"]["error_vs_reference"][-1] < 1e-12  # C = B to rounding
    assert m["A"]["error_vs_reference"][-1] < 1e-2  # A close to B
    for letter in "ABC":
        assert max(m[letter]["norm_drift"]) < 1e-12
    for name in ("snapshots.png", "errors.png", "norm_drift.png", "data.npz", "summary.json"):
        assert (tmp_path / name).exists()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["coefficients"]["a"] == "0"
    data = np.load(tmp_path / "data.npz")
    assert data["states_C"].shape == (3, 32)


def test_run_comparison_rejects_bad_dt_before_running(tmp_path):
    with pytest.raises(ValueError, match="not an integer multiple"):
        run_comparison(pdes.advection(), n_qubits=5, times=np.array([0.0, 0.123]), dt=0.01, out_dir=tmp_path)


def test_convergence_slopes(tmp_path):
    out = convergence_study(pdes.advection(), n_qubits_list=(6, 7, 8), out_dir=tmp_path)
    assert 1.8 < out["space_slope"] < 2.2
    assert 1.8 < out["time_slope"] < 2.2
