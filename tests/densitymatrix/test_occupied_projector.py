"""densitymatrix.occupied_projector honours its smearing.

It used to accept delta and never pass it on, so every width returned the
same sharp projector. The default call is what topologytk/realspace.py
makes, and it has to stay exactly as it was."""
import numpy as np
import pytest

from pyqula import densitymatrix


def _matrix():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8))
    return A + A.conj().T


def _fermi_dirac_projector_transposed(m, occ):
    e, v = np.linalg.eigh(m)
    return ((v*occ(e)) @ v.conj().T).T


@pytest.mark.parametrize("delta", [0.5])
def test_delta_is_a_fermi_dirac_width(delta):
    m = _matrix()
    ref = _fermi_dirac_projector_transposed(m, lambda e: 1/(1+np.exp(e/delta)))
    P = densitymatrix.occupied_projector(m, delta=delta)
    assert np.max(np.abs(P - ref)) < 1e-12
