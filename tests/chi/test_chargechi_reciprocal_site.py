import numpy as np
import pytest

from pyqula import geometry
from pyqula import chi


@pytest.mark.parametrize("i", [3, 6])
def test_reciprocal_charge_chi_uses_its_reference_site(i):
    """chargechi_reciprocal resolved its reference site i and then computed
    the row of site 0 whatever i was. Its result must be the Fourier
    transform of the row of site i"""
    g = geometry.chain().get_supercell(12)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    es = np.linspace(-1., 1., 5)
    row = chi.chargechi_row(h, i=i, es=es, delta=1e-3)
    row0 = chi.chargechi_row(h, i=0, es=es, delta=1e-3)
    expected = np.abs(np.fft.fft(row, axis=0)).T
    # the open chain is not translation invariant: the two sites differ
    assert np.max(np.abs(expected - np.abs(np.fft.fft(row0, axis=0)).T)) > 1e-3
    freq, es2, out = chi.chargechi_reciprocal(h, i=i, es=es, write=False)
    assert np.max(np.abs(out - expected)) < 1e-12
