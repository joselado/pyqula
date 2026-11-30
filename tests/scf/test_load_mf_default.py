"""No mean-field loop reads MF.pkl unless asked.

The spinless loops used to start from an MF.pkl left in the working
directory by default (load_mf=True), while the spinful one never read it
and refused load_mf=. Since 30 November 2026 no loop reads the file by
default (load_mf=False in the exact and KPM density-density loops), so a
result does not depend on the working directory, and VJinteraction takes
load_mf=True too.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import inout
from pyqula import meanfield
from pyqula.scftk import densitydensity


def _spy(monkeypatch):
    calls = []
    orig = densitydensity.load_cached_mf
    def spy(h0):
        calls.append(h0)
        return orig(h0)
    monkeypatch.setattr(densitydensity, "load_cached_mf", spy)
    return calls


def _write_some_mf(h):
    n = h.intra.shape[0]
    inout.save({(0, 0, 0): 0.1*np.eye(n, dtype=np.complex128)}, "MF.pkl")


def test_spinless_loop_ignores_mf_pkl_by_default(monkeypatch):
    calls = _spy(monkeypatch)
    h = geometry.chain().get_hamiltonian(has_spin=False)
    _write_some_mf(h)
    meanfield.Vinteraction(h, V1=1.0, filling=0.3, nk=6, verbose=0,
            write=False)
    assert calls == []
    meanfield.Vinteraction(h, V1=1.0, filling=0.3, nk=6, verbose=0,
            write=False, load_mf=True)
    assert len(calls) == 1


def test_kpm_loop_ignores_mf_pkl_by_default(monkeypatch):
    calls = _spy(monkeypatch)
    h = geometry.chain().get_hamiltonian(has_spin=False)
    _write_some_mf(h)
    # only the read is checked, not the state the loop reaches: the field
    # of _write_some_mf is far from this fixed point, and on 100
    # polynomials the loop does not reach tol from it in a few steps
    kw = dict(V1=1.0, filling=0.3, nk=6, npol=100, maxiter=2,
            check_convergence=False, verbose=0, write=False)
    meanfield.Vinteraction_kpm(h, **kw)
    assert calls == []
    meanfield.Vinteraction_kpm(h, load_mf=True, **kw)
    assert len(calls) == 1


def test_spinful_loop_reads_mf_pkl_only_when_asked(monkeypatch):
    """A converged mean field stored in MF.pkl starts the spinful loop at
    its fixed point with load_mf=True, so it stops at once, and is not
    read by default"""
    h = geometry.bichain().get_hamiltonian()
    kw = dict(U=3.0, filling=0.5, nk=6, mf="antiferro", tol=1e-8)
    scf = meanfield.VJinteraction(h, **kw)
    inout.save(scf.mf, "MF.pkl")
    calls = _spy(monkeypatch)
    kw.pop("mf")
    np.random.seed(0)
    cold = meanfield.VJinteraction(h, **kw)
    assert calls == []
    warm = meanfield.VJinteraction(h, load_mf=True, **kw)
    assert len(calls) == 1
    assert warm.iterations <= 1 < cold.iterations


def test_jax_route_refuses_load_mf():
    pytest.importorskip("jax")
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(NotImplementedError, match="load_mf"):
        meanfield.VJinteraction(h, U=1.0, use_jax=True, load_mf=True)
