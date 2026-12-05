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

from pyqula import algebra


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
