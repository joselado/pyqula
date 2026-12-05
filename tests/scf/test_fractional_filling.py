"""A filling between two whole numbers of states, in a finite system.

The charge asked for is the filling times the number of states, also when
that is not a whole number: the level at the Fermi energy is then partly
occupied. Before, the exact engine rounded it (16 of 66 states at
filling 0.25) and the KPM loop did not (16.35), so the two engines solved
different problems, and the KPM density matrix lost half a grid cell of
the density of states at the Fermi level in its quadrature
(future_development/sparse_kpm_mean_field.md).
"""
import numpy as np
import pytest

from pyqula import islands, meanfield
from pyqula.spectrum import get_fermi_energy_T


def _flake():
    """33-site honeycomb flake, 66 states, whose levels near 16 electrons
    are a degenerate shell"""
    return islands.get_geometry(name="honeycomb", n=2,
            nedges=3).get_hamiltonian()


def _guess():
    h = _flake()
    h.add_sublattice_imbalance(0.2)
    return h


def _trace(dm):
    m = dm[(0, 0, 0)]
    m = m.todense() if hasattr(m, "todense") else m
    return np.trace(np.array(m)).real


def test_the_fermi_search_holds_a_fractional_charge():
    """A degenerate level is shared equally by its states, and the count is
    the requested one"""
    es = np.array([-1., 0., 0., 0., 0., 1.]) # a fourfold level
    T = 1e-7
    for filling in [2.5/6, 3.2/6, 4.9/6]:
        mu = get_fermi_energy_T(es, filling, T=T, fractional=True)
        from scipy.special import expit
        f = expit(-(es - mu)/T)
        assert abs(np.sum(f) - 6*filling) < 1e-8
        assert np.ptp(f[1:5]) < 1e-12 # equal occupation of the level


@pytest.mark.parametrize("filling", [0.25])
def test_the_two_engines_hold_the_requested_charge(filling):
    """The exact engine and the KPM loop both hold filling times the
    number of states. The exact loop stalls at a residual of 5e-6 per
    matrix entry on this flake at mix=0.2, with or without a fractional
    charge, and oscillates above it. tol is per site, so 2e-5 per entry is
    66*66/33 = 132 times larger, 2.6e-3.

    The KPM loop checks the change of the field per site and the charge
    error of its lagged Fermi level, the filling error times the number of
    states, against the same tol. Its field wanders on the resolution
    floor of 400 polynomials and is still 1e-3 per site after 600
    iterations at tol=1e-5, but it dips below 1e-3 within 80 iterations,
    and the charge of the returned density matrix is then within tol in
    total. When the filling error alone was
    held to tol, the loop stopped at tol=3e-2 with the charge 0.5 off. The
    total energies are not compared: the KPM loop has a second fixed point
    here, held by the Chebyshev broadening
    (future_development/sparse_kpm_mean_field.md)"""
    kw = dict(V1=1.0, filling=filling, mix=0.2, maxiter=400, verbose=0,
            load_mf=False, write=False)
    ed = meanfield.Vinteraction(_flake(), mf=_guess(), tol=2.6e-3, **kw)
    n = 66
    assert ed.converged
    assert abs(_trace(ed.dm) - filling*n) < 1e-6
    for tol in [3e-2, 1e-3]:
        kpm = meanfield.Vinteraction_kpm(_flake(), mf=_guess(), npol=400,
                tol=tol, **kw)
        assert kpm.converged
        assert abs(_trace(kpm.dm) - filling*n) < tol
