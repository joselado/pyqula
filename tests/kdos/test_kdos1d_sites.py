import numpy as np

from pyqula import geometry, kdos


def test_kdos1d_sites_counts_one_state_and_leaves_the_hamiltonian():
    """The k-resolved density of states of one site holds one state at every
    k, and computing it does not change the storage of the Hamiltonian it is
    given, which decides the solver of whatever is computed next with it."""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    before = h.intra.copy()
    out = kdos.kdos1d_sites(h, sites=[1], scale=3., nk=41, npol=60)
    for (k, es, ds) in out[::10]:
        assert abs(np.trapezoid(ds, es) - 1.) < 5e-2
    assert not h.is_sparse and isinstance(h.intra, np.ndarray)
    assert np.array_equal(h.intra, before)
