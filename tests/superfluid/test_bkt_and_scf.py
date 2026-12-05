"""BKT temperature, and the superfluid weight of a self-consistent
attractive-Hubbard superconductor."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw
from pyqula.kpointstk.kmesh import kmesh


def _square_swave(mu=-0.7, delta=0.4):
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(mu)
    h.add_swave(delta)
    return h


def test_bkt_temperature_satisfies_its_defining_self_consistency():
    """T_BKT = (pi/8) D_s(T_BKT) is the definition, so the returned
    temperature must satisfy it -- evaluated with the same mesh."""
    h = _square_swave()
    nk = 12
    tb = sw.bkt_temperature(h, nk=nk)
    assert tb > 0.
    d = sw.superfluid_weight(h, nk=nk, T=tb)
    rhs = np.pi/8.*np.sqrt(np.linalg.det(d))
    assert abs(tb-rhs) < 1e-5*tb, (tb, rhs)


def test_bkt_temperature_requires_two_dimensions():
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    with pytest.raises(NotImplementedError):
        sw.bkt_temperature(h, nk=10)


def _honeycomb_swave():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(-0.4)
    h.add_swave(0.3)
    return h


def test_the_temperature_function_is_the_weight_computed_from_scratch():
    """superfluid_weight_function diagonalizes every k-point once and then
    only re-evaluates the Fermi factors; at any T it must give the tensor
    superfluid_weight computes from scratch at that T"""
    h = _honeycomb_swave()
    ks = kmesh(2, nk=6)
    D = sw.superfluid_weight_function(h, ks=ks)
    for T in [0., 0.02, 0.07, 0.3]:
        ref = sw.superfluid_weight(h, ks=ks, T=T)
        assert np.max(np.abs(D(T)-ref)) < 1e-12*max(1., np.max(np.abs(ref)))
