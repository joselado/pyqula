import numpy as np
import pytest

from pyqula import geometry


def _hubbard_chain(U=1.0):
    g = geometry.chain()
    h = g.get_hamiltonian(has_spin=True)
    n = h.intra.shape[0]//2
    m = np.zeros((2*n, 2*n), dtype=np.complex128)
    for i in range(n):
        m[2*i, 2*i+1] = U/2.
        m[2*i+1, 2*i] = U/2.
    h.V = {(0, 0, 0): m}
    return h


# NOTE every Hamiltonian in this module has its H.V set by hand and no
# h.Vchannels, which is exactly the case the guard still rejects: without
# the SCF's record of the three spin channels there is no way to tell an
# isotropic exchange (which the RPA can now dress, see
# tests/chi/test_exchange_channels_rpa.py) from an anisotropic one or from
# a density-density interaction. The guard is about missing information,
# not about the number of keys as such.


def test_get_magnon_bands_raises_immediately_for_nononsite_v_without_a_scf():
    """A dedicated, fast (no SCF) check that the public API surface
    (Hamiltonian.get_magnon_bands) actually raises, not just the internal
    helper -- complements the slow, real-SCF checks in
    tests/scf/test_rpa_nononsite_ferro_chain.py and
    tests/scf/test_rpa_nononsite_rotational_symmetry.py."""
    h = _hubbard_chain()
    h.V[(1, 0, 0)] = h.V[(0, 0, 0)]*0.1
    with pytest.raises(ValueError):
        h.get_magnon_bands(nq=2, energies=np.linspace(-0.1, 0.1, 3), nk=1)
