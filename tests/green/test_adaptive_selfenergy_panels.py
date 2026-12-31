"""The adaptive k-integral of the 2d Bloch selfenergy (mode="adaptive")
starts from 32 panels. Started from the whole zone, the first test of the
adaptive Simpson rule compares 3 and 5 points, which miss a harmonic of
period 1/4 in the same way, so a smooth integrand stopped there: the local
Green's function of the square lattice just above the band came out 2e-2
off, where 100 uniform k-points were 2e-7 off. The adaptive result agrees
with a converged uniform mesh, which is an independent route."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import integration
from pyqula.greentk.selfenergy import bloch_selfenergy
from pyqula.greentk.supercell import supercell_green


def test_a_harmonic_of_period_a_quarter_is_integrated():
    """1 + cos(8 pi x) takes the value 2 at the 5 points of the first
    test, and its integral over [0,1] is 1"""
    f = lambda x: np.array([[1. + np.cos(8.*np.pi*x)]])
    assert abs(integration.integrate_matrix(f, eps=1e-6)[0, 0] - 2.) < 1e-12
    out = integration.integrate_matrix_panels(f, eps=1e-6)[0, 0]
    assert abs(out - 1.) < 1e-6


def _square():
    return geometry.square_lattice().get_hamiltonian(has_spin=False)


@pytest.mark.parametrize("case", [
    (_square, 4.05, 1e-3, 100), # above the band
    ])
def test_the_adaptive_selfenergy_matches_a_converged_mesh(case):
    (build, energy, delta, nk) = case
    h = build()
    g = bloch_selfenergy(h, energy=energy, delta=delta, mode="adaptive")[0]
    ref = bloch_selfenergy(h, energy=energy, delta=delta, nk=nk,
                           mode="renormalization")[0]
    assert np.max(np.abs(g-ref)) < 1e-3*np.max(np.abs(ref))


@pytest.mark.parametrize("scale", [1e3, 1./32.])
def test_the_green_function_does_not_depend_on_the_unit_of_energy(scale):
    """H -> s H with E -> s E and delta -> s delta takes G to G/s, for the
    unit cell in the two adaptive modes, for a supercell and for a chain"""
    h = _square()
    chain = geometry.chain().get_hamiltonian(has_spin=False)
    routes = [
        lambda s: bloch_selfenergy(h*s, energy=.5*s, delta=1e-2*s)[0],
        lambda s: bloch_selfenergy(h*s, energy=.5*s, delta=.3*s,
                                   mode="full_adaptive")[0],
        lambda s: supercell_green(h*s, 2, energy=.5*s, delta=1e-2*s,
                                  mode="adaptive"),
        lambda s: bloch_selfenergy(chain*s, energy=.5*s, delta=1e-3*s)[0]]
    for f in routes:
        ref = f(1.)
        assert np.max(np.abs(scale*f(scale)-ref)) < 1e-6*np.max(np.abs(ref))


def test_the_second_hopping_counts_in_any_unit_of_energy():
    """The chain with hoppings s and s/2 to the first and the second cell,
    against the average of 1/(E - E_k) over the Brillouin zone, for the
    cell and for the first one of a supercell"""
    h = geometry.chain().get_hamiltonian(has_spin=False, tij=[1., .5])
    k = 2.*np.pi*np.arange(400)/400
    ref = np.mean(1./(.3+.1j - 2.*np.cos(k) - np.cos(2.*k)))
    for s in [1., 1e-8]:
        (e, delta) = (.3*s, .1*s)
        g = bloch_selfenergy(h*s, energy=e, delta=delta)[0]
        gs = supercell_green(h*s, 3, energy=e, delta=delta)
        assert abs(g[0, 0]*s - ref) < 1e-5
        assert abs(gs[0, 0]*s - ref) < 1e-5


@pytest.mark.parametrize("lattice", [geometry.chain, geometry.square_lattice])
def test_the_green_function_does_not_depend_on_the_spin_axis(lattice):
    """The trace of G with a field of 20 hoppings along x, where the field
    couples the two spins of the cell, and along z, where it does not"""
    gs = []
    for b in ([20., 0., 0.], [0., 0., 20.]):
        h = lattice().get_hamiltonian()
        h.add_zeeman(b)
        gs.append([np.trace(bloch_selfenergy(h, energy=20.+x, delta=1e-3)[0])
                   for x in (-1.99, .3, 1.99)])
    (gx, gz) = np.array(gs)
    assert np.max(np.abs(gx-gz)/np.abs(gz)) < 1e-3
