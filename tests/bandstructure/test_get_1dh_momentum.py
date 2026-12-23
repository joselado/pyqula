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


def test_the_drude_weight_of_the_chain_is_along_a2():
    """On a cell with a1=(1,0,0) and a2=(0,2,0) the chain runs along y with
    the band 2cos(k_y) + 2cos(2 pi k), and the first term is the plain chain
    in units of its hopping, so its Drude weight at a shifted Fermi level is
    the oracle"""
    k = 0.1
    h = geometry.square_lattice().get_supercell((1,2)).get_hamiltonian(
            has_spin=False)
    d = np.real(h.get_1dh(k=k).get_drude_weight(nk=200,T=0.05))
    h0 = geometry.bichain().get_hamiltonian(has_spin=False)
    h0.add_onsite(2*np.cos(2*np.pi*k))
    d0 = np.real(h0.get_drude_weight(nk=200,T=0.05))
    assert d0[0,0]>0.1 # a metal
    assert np.max(np.abs(d-np.diag([0.,d0[0,0],0.])))<1e-8
    # and a supercell of the chain repeats its sites along y
    g = h.get_1dh(k=k).get_supercell(2).geometry
    assert np.max(np.abs(g.a1-np.array([0.,4.,0.])))<1e-10
    assert np.max(np.abs(np.diff(np.sort(g.r[:,1]))-1.))<1e-10
