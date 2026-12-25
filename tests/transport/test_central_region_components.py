"""A central region with a spin or an electron-hole component that the leads
do not have, against the closed forms of one site between two chains."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures

DELTA = 1e-7


def _build(h, hc, **kwargs):
    return heterostructures.build(h, h, central=[hc], **kwargs)


def _superconducting_site(D):
    """Normal leads without the Nambu basis, and a site with pairing D"""
    h = geometry.chain().get_hamiltonian()
    hc = h.copy()
    hc.add_swave(D)
    return h, hc


def test_superconducting_site_between_normal_leads():
    """At zero energy the normal and the Andreev reflection are
    (D^2/(4+D^2))^2 and 4D^2/(4+D^2)^2, and G = 2(1-R+A)"""
    D = 0.7
    R, A = (D**2/(4+D**2))**2, 4*D**2/(4+D**2)**2
    ht = _build(*_superconducting_site(D))
    assert np.isclose(ht.didv(energy=0., delta=DELTA), 2*(1-R+A), atol=1e-5)


@pytest.mark.parametrize("J", [[0., 0., 0.5], [0.5, 0., 0.]])
def test_magnetic_site_between_spinless_leads(J):
    """The two spins see the potentials J and -J, and the transmission of
    each is 1/(1+J^2/(4-E^2)) whatever the direction of the field"""
    E = 0.3
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = h.copy()
    hc.add_exchange(J)
    G = _build(h, hc).landauer(energy=E, delta=DELTA)
    assert np.isclose(G, 2/(1+0.25/(4-E**2)), atol=1e-5)


def test_a_coupling_without_the_hole_component_is_refused():
    """The coupling of the electrons alone cuts the junction"""
    h, hc = _superconducting_site(0.3)
    C = np.zeros((4, 2))
    C[:2, :2] = np.identity(2)
    with pytest.raises(ValueError):
        _build(h, hc, left_coupling=C, right_coupling=C)
