"""A mean-field Hamiltonian and the interaction it carries change together
under a change of the unit of energy: 2*h is the state of 2*H0 with the
interaction 2*U, so its magnons are those of h times two, with the Goldstone
mode at zero. h+h has the same matrices and interaction, and adding a term with
no loop does not depend on the order. The temperature is an energy too, so the
occupations of a*h are those of h, or of its holes when a is negative.
"""

import numpy as np

from pyqula import geometry
from pyqula.bsetk.realspace import TruncatedTDHF

NK = 4


def test_scaling_a_mean_field_keeps_its_magnons():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h = h.get_mean_field_hamiltonian(U=4., filling=0.5, nk=NK, tol=1e-9,
            mf="antiferro")
    q = [0.2, 0.1, 0.]
    e = np.sort(np.real(h.get_magnon_energies(q=q, nk=NK)))[:2]
    assert e[0] > 0.1 # a magnon at a finite momentum
    for h2 in (2.*h, h*2., h + h):
        assert h2.get_goldstone_residual(nk=NK) < 1e-6
        e2 = np.sort(np.real(h2.get_magnon_energies(q=q, nk=NK)))[:2]
        assert np.max(np.abs(e2 - 2*e)) < 1e-6
    h0 = 0.*h # no hoppings and no interaction
    for h2 in (h + h0, h0 + h):
        assert h2.get_goldstone_residual(nk=NK) < 1e-6
        assert (h2.filling, h2.nk) == (h.filling, h.nk)


def test_the_temperature_follows_the_unit_of_energy():
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_onsite(0.4)
    h.temperature = 0.5
    n = h.get_filling(nk=100)
    assert 0.05 < 0.5 - n # the onsite energy empties the bands
    for a in (-1., -2.): # the holes of h, at the same T in units of a
        assert abs((a*h).get_filling(nk=100) + n - 1.) < 1e-10
    h0 = geometry.bichain().get_hamiltonian(has_spin=False, tij=[0.5])
    h0.temperature = h.temperature
    hs = geometry.bichain().get_hamiltonian(has_spin=False, tij=[1.5])
    hs.add_onsite(0.4)
    hs.temperature = 0.5 # the sum built directly
    for h2 in (h + h0, h0 + h):
        assert abs(h2.get_filling(nk=100) - hs.get_filling(nk=100)) < 1e-10


def test_the_relative_goldstone_residual_has_no_unit():
    """How far a loosely converged antiferromagnet is from its Goldstone
    mode, over the scale of its own energies, is the same number in any unit
    of energy, on a k-mesh and on a finite cluster"""
    g = geometry.bichain()
    kw = dict(U=3., filling=0.5, mf="antiferro", tol=1e-3)
    h = g.get_hamiltonian().get_mean_field_hamiltonian(nk=8, **kw)
    r = h.get_goldstone_residual()
    assert 1e-8 < r < 1e-2 # not converged to roundoff
    g = g.get_supercell(4)
    g.dimensionality = 0
    hc = g.get_hamiltonian().get_mean_field_hamiltonian(**kw)
    rc = TruncatedTDHF(hc).goldstone_residual()
    assert 1e-8 < rc < 1e-2
    for a in (10., 0.01):
        assert abs((a*h).get_goldstone_residual()/r - 1.) < 1e-6
        assert abs(TruncatedTDHF(a*hc).goldstone_residual()/rc - 1.) < 1e-6
