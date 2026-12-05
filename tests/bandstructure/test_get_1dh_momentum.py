"""h.get_1dh(k) is the 2d Hamiltonian as a chain along a2 at the momentum k
along a1. Its default k=[0.0], and any one-element list, raised a shape
error in the 2d Bloch phase; only a bare number worked."""
import numpy as np

from pyqula import geometry


def eigs(m):
    return np.linalg.eigvalsh(np.array(m))


def test_the_chain_has_the_bands_of_the_2d_hamiltonian():
    """The chain at k along a1 and kc along a2 is the 2d Hamiltonian at
    (k, kc)"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hk = h.get_hk_gen()
    for k in [0.,0.2,0.37]:
        for kc in [0.,0.3]:
            h1 = h.get_1dh(k=[k])
            e1 = eigs(h1.get_hk_gen()([kc,0.,0.]))
            assert np.max(np.abs(e1-eigs(hk([k,kc,0.]))))<1e-10
