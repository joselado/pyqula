import numpy as np
import pytest

from pyqula import geometry
from pyqula.meanfield import VJinteraction


def _seeded_chain(filling, direction=(0., 0., 1.)):
    """A chain with a small persistent exchange seed field plus a matching
    initial mean-field guess, following the same recipe
    tests/chi/test_magnon_bands.py uses for the honeycomb island: without
    a seed, the trivial (unmagnetized) paramagnetic solution is also a
    valid SCF fixed point, so the seed is what selects the magnetized one."""
    g = geometry.chain()
    h = g.get_hamiltonian()
    v = np.array(direction)
    h.add_exchange(1e-2*v)
    mf = h.copy()
    mf.add_exchange(0.5*v)
    return h, mf


@pytest.mark.slow
def test_vjinteraction_v1_only_converges_ferromagnetic_at_low_filling():
    """A chain with ONLY a nearest-neighbor density-density interaction
    (V1, no onsite U, no explicit exchange J) must be able to spontaneously
    magnetize at low filling: V1's Fock (exchange) contribution to the
    Hartree-Fock mean field favours same-spin alignment on neighboring
    sites (the same mechanism behind extended-Hubbard-model itinerant
    ferromagnetism), and the divergent 1D density of states at the bottom
    of the band makes this instability easy to trigger there. This is the
    physical motivation for supporting non-onsite interactions in the RPA
    machinery at all."""
    h, mf = _seeded_chain(filling=0.1)
    scf = VJinteraction(h, V1=1.1, filling=0.1, mf=mf, nk=200, mix=0.2,
                         tol=1e-8, maxiter=1000)
    assert scf.converged
    hmf = scf.hamiltonian
    mz = hmf.get_vev("sz")
    assert abs(mz[0]) > 0.05, f"expected a sizable ferromagnetic moment, got {mz}"
    # H.V picks up the neighbor-shell (non-onsite) keys, which is what sends
    # the spin response to the pair basis (see
    # test_magnon_bands_of_a_v1_only_ferromagnet_come_from_the_pair_basis)
    assert len(hmf.V) > 1
    assert (0, 0, 0) in hmf.V
