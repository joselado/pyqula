import numpy as np
import pytest

from pyqula import geometry
from pyqula import chi


@pytest.mark.parametrize("i", [3])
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


def test_an_index_past_the_last_site_is_refused():
    """A response of an orbital or a site that is not in the system does not
    exist, so an index past the last one raises"""
    g = geometry.chain().get_supercell(6)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    es = np.array([0.3])
    for f in (lambda: chi.chargechi(h, i=6, j=0, es=es),
              lambda: chi.chargechi(h, i=0, j=6, es=es),
              lambda: chi.chargechi_row(h, i=6, es=es),
              lambda: chi.static_charge_correlator(h, i=0, j=6)):
        with pytest.raises(ValueError):
            f()


def test_a_superconductor_is_refused():
    """The density response of a superconductor has an anomalous part, which
    these sums over orbitals do not have"""
    g = geometry.chain().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_swave(0.3)
    es = np.array([0.3])
    for f in (lambda: chi.chargechi(h, i=0, j=4, es=es),
              lambda: chi.chargechi_reciprocal(h, es=es, write=False)):
        with pytest.raises(NotImplementedError):
            f()
