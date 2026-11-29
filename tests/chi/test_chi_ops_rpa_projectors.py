"""chi_ops_RPA takes the operator-projector products pAs/pBs of
build_ops_projectors in place of ops, as rpa_kernel_poles_ops does. It
used to read len(ops) first and crash when only pAs/pBs were given."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import rpa, spinchi


def _setup():
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0., 0., 0.4])
    h.add_rashba(0.3)
    ops = spinchi._full_spin_operators(h)
    kw = dict(energies=np.array([0.3, 0.7]), delta=0.05, nk=20,
              q=[0.13, 0., 0.])
    return h, ops, kw


def test_projectors_agree_with_ops():
    h, ops, kw = _setup()
    (_, c0) = rpa.chi_ops_RPA(h, ops=ops, V=None, **kw)
    pAs, pBs = rpa.build_ops_projectors(h, ops)
    (_, c1) = rpa.chi_ops_RPA(h, pAs=pAs, pBs=pBs, V=None, **kw)
    assert np.allclose(c0, c1)


def test_sequential_mode_asks_for_ops(monkeypatch):
    h, ops, kw = _setup()
    pAs, pBs = rpa.build_ops_projectors(h, ops)
    monkeypatch.setattr(rpa, "mode_rpa", "sequential")
    with pytest.raises(ValueError, match="needs ops"):
        rpa.chi_ops_RPA(h, pAs=pAs, pBs=pBs, V=None, **kw)
