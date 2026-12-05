"""Vendored upstream test suite for `pyqula.qutecipytk`.

`src/pyqula/qutecipytk/` is a verbatim vendor of https://github.com/joselado/qutecipy
at commit 6df39e7 (MIT). These are that project's own 16 test files, copied here
so the port stays validated: if someone edits the vendored source, or re-vendors
from a newer upstream, one command says whether it still behaves.

The only change from upstream is the import rewrite
`qutecipy.` -> `pyqula.qutecipytk.`, applied mechanically. Keep it that way --
do not hand-edit assertions or add pyqula-specific cases here, or the next
re-vendor has to be reconciled by hand. pyqula's own tests for how it *uses*
the port (topology.chern(integration="qtci"), get_dm_qtci) live in
tests/topology/ and tests/scf/ instead.

Everything here is marked `slow` from this file rather than by decorating the
16 files individually, which would be 16 more diffs against upstream. The full
directory takes ~6.5 min, dominated by the tensor-cross-interpolation
convergence tests.

    python -m pytest tests/qutecipy          # run them
    python -m pytest tests -m "not slow"     # skip them (and the rest of the slow suite)

By default only the cases in KEEP run: the parts of the port that pyqula calls
(crossinterpolate, integrate, the Gauss-Kronrod nodes, the quantics grids, the
rank-revealing LU inside TCI2). The rest is deselected here, so the 16 files
stay verbatim. The whole upstream suite runs with PYQULA_FULL_SUITE=1, the
sweep to do after a re-vendor or before a release.
"""
import os
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent
FULL_SUITE = os.environ.get("PYQULA_FULL_SUITE", "") == "1"
KEEP = {  # (file, test name with its parameter id, if any)
    ("test_cachedfunction.py", "test_cache"),
    ("test_gausskronrod.py", "test_exact_for_polynomials_up_to_degree"),
    ("test_integration.py", "test_integrate_real_polynomials"),
    ("test_integration.py", "test_integrate_complex_polynomials"),
    ("test_matrixlu.py", "test_rrlu_exact_low_rank"),
    ("test_matrixluci.py", "test_luci_exact_low_rank"),
    ("test_quantics.py", "test_2d_roundtrip_all_unfolding_schemes[grouped]"),
    ("test_quantics.py", "test_discretized_grid_unit_interval"),
    ("test_quantics.py", "test_quantics_function_adapter"),
    ("test_tensorci2.py", "test_lorentz_mps"),
    ("test_tensorci2.py", "test_sum_matches_true_value"),
    ("test_tensortrain.py", "test_compress_svd"),
}


def pytest_collection_modifyitems(config, items):
    """Mark every test in this directory `slow`, and deselect the ones not in
    KEEP unless PYQULA_FULL_SUITE=1. The hook receives the items of the whole
    session, not only the ones of this directory, so the test path is
    checked: marking them all made `pytest tests -m "not slow"` deselect the
    whole suite."""
    selected, deselected = [], []
    for item in items:
        path = pathlib.Path(item.path).resolve()
        if HERE in path.parents:
            item.add_marker(pytest.mark.slow)
            if not FULL_SUITE and (path.name, item.name) not in KEEP:
                deselected.append(item)
                continue
        selected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
