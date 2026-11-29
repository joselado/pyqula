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


def test_a_harmonic_of_period_a_quarter_is_integrated():
    """1 + cos(8 pi x) takes the value 2 at the 5 points of the first
    test, and its integral over [0,1] is 1"""
    f = lambda x: np.array([[1. + np.cos(8.*np.pi*x)]])
    assert abs(integration.integrate_matrix(f, eps=1e-6)[0, 0] - 2.) < 1e-12
    out = integration.integrate_matrix_panels(f, eps=1e-6)[0, 0]
    assert abs(out - 1.) < 1e-6


def _square():
    return geometry.square_lattice().get_hamiltonian(has_spin=False)


def _swave():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(3.0)
    h.add_swave(0.2)
    return h


@pytest.mark.parametrize("case", [
    (_square, 4.05, 1e-3, 100), # above the band
    (_swave, 0.0, 1e-3, 100), # in the superconducting gap
    (_square, 0.5, 1e-2, 1600), # in the band
    ])
def test_the_adaptive_selfenergy_matches_a_converged_mesh(case):
    (build, energy, delta, nk) = case
    h = build()
    g = bloch_selfenergy(h, energy=energy, delta=delta, mode="adaptive")[0]
    ref = bloch_selfenergy(h, energy=energy, delta=delta, nk=nk,
                           mode="renormalization")[0]
    assert np.max(np.abs(g-ref)) < 1e-3*np.max(np.abs(ref))
