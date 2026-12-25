# Tests of the band window of the optical conductivity
# (conductivitytk/kubowindow.py): only the bands close to the Fermi level
# are diagonalized and paired. Each test checks the window against the
# calculation with all the bands, or two integrations against each other,
# never against a recorded number.
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity


def _disordered_supercell(n=2, w=0.4, seed=1, has_spin=False):
    """n x n supercell of the gapped honeycomb lattice with a random onsite
    energy of width w, which removes every degeneracy and every symmetry
    of the matrix elements"""
    g = geometry.honeycomb_lattice().get_supercell(n)
    h = g.get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.3)
    rng = np.random.default_rng(seed)
    h.add_onsite(lambda r: w*(rng.random()-0.5))
    return h


def test_window_with_every_band_is_the_full_calculation():
    """A window that holds every band keeps every pair, so it must give the
    full result to rounding, for the energy and the count forms and for
    the grid and the triangle integrations. The velocities are rotated
    another way (the commutator i[H,r] becomes (E_n - E_m) r_nm), which is
    exact for eigenvectors."""
    h = _disordered_supercell()
    ws = np.linspace(0., 4., 9)
    for integration in ["grid", "triangle"]:
        kw = dict(energies=ws, nk=12, T=0.02, delta=0.05,
                integration=integration)
        _, s0 = conductivity.optical_conductivity(h, **kw)
        _, s1 = conductivity.optical_conductivity(h, ewindow=100., **kw)
        _, s2 = conductivity.optical_conductivity(h, nv=8, nc=8, **kw)
        scale = np.max(np.abs(s0))
        assert np.max(np.abs(s1-s0)) < 1e-10*scale
        assert np.max(np.abs(s2-s0)) < 1e-10*scale


def test_window_does_not_cut_a_degenerate_multiplet():
    """Every band of a spinful copy is a degenerate pair. A window of one
    band below and one above the Fermi level would keep one state of each
    pair, a combination fixed by the eigensolver and not by the physics;
    the range is grown to whole multiplets instead, so it gives the same
    result as two bands on each side."""
    h = _disordered_supercell(has_spin=True)
    kw = dict(energies=np.linspace(0.5, 3., 6), nk=10, T=0.02, delta=0.05,
            integration="triangle")
    _, s1 = conductivity.optical_conductivity(h, nv=1, nc=1, **kw)
    _, s2 = conductivity.optical_conductivity(h, nv=2, nc=2, **kw)
    assert np.max(np.abs(s1-s2)) < 1e-10*np.max(np.abs(s2))


def test_window_needs_the_bands_of_both_sides():
    """A count on one side only leaves no band to make a transition to, and
    the conductivity of an insulator would be zero"""
    h = _disordered_supercell()
    with pytest.raises(ValueError, match="both nv"):
        conductivity.optical_conductivity(h, nv=4, nk=4, energies=[2.])
