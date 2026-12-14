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


def _broken_guess():
    """The guess above with an exchange field along z on one site, which
    breaks the spin rotation and the rotations of the flake"""
    h = _guess()
    r0 = h.geometry.r[0]
    h.add_exchange(lambda r: [0., 0., 0.3] if np.linalg.norm(r - r0) < 1e-6
            else [0., 0., 0.])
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
    number of states, 16.5 electrons, and reach the same state.

    The flake has two stationary points of the mean-field energy at this
    filling. The symmetric state, which a guess that keeps the symmetries
    of the flake leads to, has 2.5 electrons in a fourfold level at the
    Fermi energy and is a saddle. The state below it breaks the
    symmetries, with one level half filled and a moment of 0.5. The loops
    follow their guess, so the comparison starts from a guess that breaks
    the symmetries and ends on the stable state: the exact loop at
    tol=1e-6, then the KPM loop from the exact mean field. tol is per
    site.

    The KPM loop checks the change of the field per site and the charge
    error of its lagged Fermi level, the filling error times the number of
    states, against the same tol, so the charge of the returned density
    matrix is within tol in total. When the filling error alone was held
    to tol, the loop stopped at tol=3e-2 with the charge 0.5 off. At 400
    polynomials the kernel width, 0.024, is half the splitting that
    carries the moment, so the KPM loop holds the broken state: at
    tol=1e-3 it stops after 16 iterations with 16.499994 electrons
    (future_development/sparse_kpm_mean_field.md)"""
    kw = dict(V1=1.0, filling=filling, verbose=0, load_mf=False, write=False)
    n = 66
    symmetric = meanfield.Vinteraction(_flake(), mf=_guess(), mix=1.0,
            tol=1e-6, maxiter=3000, **kw)
    ed = meanfield.Vinteraction(_flake(), mf=_broken_guess(), mix=1.0,
            tol=1e-6, maxiter=3000, **kw)
    assert symmetric.converged and ed.converged
    assert abs(_trace(ed.dm) - filling*n) < 1e-6
    # the guess decides the state, and the broken one is lower
    assert ed.total_energy < symmetric.total_energy - 0.05
    for tol in [3e-2, 1e-3]:
        kpm = meanfield.Vinteraction_kpm(_flake(), mf=ed.mf, npol=400,
                mix=0.2, maxiter=400, tol=tol, **kw)
        assert kpm.converged
        assert abs(_trace(kpm.dm) - filling*n) < tol
    # the same state: the energies at tol=1e-3 differ by 8.4e-4, against
    # 0.07 between the two stationary points
    assert abs(kpm.total_energy - ed.total_energy) < 2e-3
