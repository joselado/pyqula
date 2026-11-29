"""A crystal without hopping carries no current, so every integration of
the Kubo conductivity gives zero, as the grid one does. The triangle and
KPM integrations used to crash on a reduction over the empty list of
active Cartesian directions."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula.conductivitytk import kpmkubo


def _atomic(dim):
    """Two orbitals per cell, a staggered onsite energy and no hopping"""
    if dim==1: g = geometry.chain().get_supercell(2)
    else: g = geometry.square_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False, tij=lambda r1, r2: 0.)
    h.add_onsite(lambda r: 0.5 if r[0] > 0.5 else -0.5)
    return h


@pytest.mark.parametrize("dim,integration,kw", [
    (1, "grid", {}), (1, "triangle", {}),
    (2, "triangle", {}), (2, "qtci", {}),
    (1, "kpm", dict(trace="exact")), (1, "kpm", dict(seed=1)),
    ])
def test_optical_conductivity_is_zero(dim, integration, kw):
    h = _atomic(dim)
    (_, s) = conductivity.optical_conductivity(h, energies=[0., 0.5, 1.],
            nk=8, delta=0.2, integration=integration, **kw)
    assert s.shape == (3, 3, 3)
    assert np.allclose(s, 0.)


def test_kpm_dc_conductivity_and_sum_rule_are_zero():
    h = _atomic(1)
    s = kpmkubo.dc_conductivity(h, nk=8, trace="exact")
    assert np.allclose(s, 0.)
    w = kpmkubo.sum_rule_weight(h, nk=8, trace="exact")
    assert np.allclose(w, 0.)
