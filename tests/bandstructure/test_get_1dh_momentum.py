"""h.get_1dh(k) is the 2d Hamiltonian as a chain along a2 at the momentum k
along a1. Its default k=[0.0], and any one-element list, raised a shape
error in the 2d Bloch phase; only a bare number worked."""
import numpy as np

from pyqula import geometry


def eigs(m):
    return np.linalg.eigvalsh(np.array(m))


def test_get_1dh_takes_a_number_or_a_one_element_list():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h0 = h.get_1dh(0.)
    for h1 in [h.get_1dh(),h.get_1dh(k=[0.])]:
        assert np.max(np.abs(np.array(h1.intra)-np.array(h0.intra)))<1e-12
        assert np.max(np.abs(np.array(h1.inter)-np.array(h0.inter)))<1e-12
    ha,hb = h.get_1dh(k=0.2),h.get_1dh(k=[0.2])
    assert np.max(np.abs(np.array(ha.intra)-np.array(hb.intra)))<1e-12
    assert np.max(np.abs(np.array(ha.inter)-np.array(hb.inter)))<1e-12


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
