"""Public entry points that could not run at all: two that called exit()
-- which kills the caller's interpreter with no traceback and no failing
status, so a script simply stops -- and one that raised NameError on an
undefined name before reaching anything it meant to do. The fourth, the
stub unfolding.unfolded_bands, was removed with the rest of the dead code
of unfolding.py.

These live here rather than in tests/algebra or tests/energetics because
the code they cover is spread over modules with no single matching topic
directory.
"""

import numpy as np
import pytest

from pyqula import geometry, algebra, specialhamiltonian
from pyqula.energeticstk.alloytk import Alloy


def test_alloy_energy_returns_instead_of_exiting():
    """Alloy.get_energy went through get_energy_i, whose second statement
    was a debug leftover `print(len(r)); exit()`. The energy is a pure
    pair sum over the sites and their 27 periodic images in the -1..1
    range setup_distances uses, so a unit interaction counts them: n*n*27
    for n sites, whatever the lattice is."""
    n = 4
    g = geometry.chain().supercell(n)
    a = Alloy(g)
    assert a.get_energy() == 0.0  # the default interaction is zero
    a.fenergy = lambda d, si, sj: 1.0  # count every pair and image
    a.setup_interaction()  # rewire get_energy_i to the default path
    assert abs(a.get_energy() - n*n*27) < 1e-8


def test_spectral_gap_enlarges_the_window():
    """algebra.spectral_gap's fallback for 'no state of one sign among the
    computed ones' called gap(), a name that does not exist, so it raised
    NameError exactly when it was needed; and it asked smalleig for a
    hardcoded 10 eigenvalues instead of numw, so enlarging the window
    could not have helped even with the name right. Oracle: the gap of a
    matrix whose spectrum is known by construction."""
    np.random.seed(3)
    n = 30
    d = np.concatenate([np.linspace(-100., -80., 18), np.linspace(1., 12., 12)])
    q, _ = np.linalg.qr(np.random.random((n, n)) + 1j*np.random.random((n, n)))
    m = q@np.diag(d)@np.conjugate(q).T
    m = (m + np.conjugate(m).T)/2.  # Hermitian, spectrum d
    # the 10 eigenvalues closest to zero are all positive here, so the
    # first pass finds no valence state and the fallback has to fire
    assert np.min(algebra.smalleig(m, numw=10)) > 0.
    assert abs(algebra.spectral_gap(m) - (80. + 1.)) < 1e-8


def test_triangular_pi_flux_returns_without_printing(capsys):
    """A bare exit() made the `return h` unreachable, and a guard printed
    seven matrices to stdout. The function returns its Hamiltonian, and
    prints nothing; its physics is tested in
    tests/hopping/test_triangular_pi_flux.py"""
    h = specialhamiltonian.triangular_pi_flux(has_spin=False)
    assert "[[" not in capsys.readouterr().out
    assert h.intra.shape[0] == 2  # the two-site pi-flux cell
