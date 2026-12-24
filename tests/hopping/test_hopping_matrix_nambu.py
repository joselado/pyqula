"""A hopping added after the pairing is the hopping added before it."""
import numpy as np

from pyqula import geometry


def _complex_hopping(rs1, rs2):
    """First-neighbor hopping with a phase that is odd in the bond, so it is
    Hermitian and breaks time reversal"""
    d = np.array(rs2)[None, :, :]-np.array(rs1)[:, None, :]
    bond = np.abs(np.sum(d*d, axis=-1)-1.) < 1e-3
    return np.where(bond, 0.3*np.exp(1j*(0.7*d[..., 0]+0.4*d[..., 1])), 0.)


def test_a_hopping_added_after_the_pairing_has_its_hole_part():
    """The Bogoliubov-de Gennes H(k) of a honeycomb supercell with Rashba, a
    tilted exchange and a finite pairing does not depend on the order in
    which a complex hopping, a Kekule or a chiral Kekule coupling and the
    pairing are added. Its hole block is, by hand, -sy h(-k)^* sy of the
    normal Hamiltonian"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    k = np.array([0.13, 0.37, 0.])
    n = 2*len(g.r) # states of the normal cell
    # electrons in the first two entries of each site, holes in the others
    ie = np.array([4*i+s for i in range(n//2) for s in range(2)])
    sy = np.kron(np.identity(n//2), [[0., -1j], [1j, 0.]])
    for term in (lambda h: h.add_hopping_matrix(_complex_hopping),
                 lambda h: h.add_kekule(0.2),
                 lambda h: h.add_chiral_kekule(t1=0.2, t2=0.1)):
        h0 = g.get_hamiltonian()
        h0.add_rashba(0.2)
        h0.add_exchange([0.1, 0.2, 0.3])
        h1 = h0.copy()
        term(h1) # the normal state with the term
        h2 = h1.copy() ; h2.add_swave(0.2)
        h3 = h0.copy() ; h3.add_swave(0.2) ; term(h3)
        m1, m1m = np.array(h1.get_hk_gen()(k)), np.array(h1.get_hk_gen()(-k))
        m2, m3 = np.array(h2.get_hk_gen()(k)), np.array(h3.get_hk_gen()(k))
        assert np.max(np.abs(m1-np.array(h0.get_hk_gen()(k)))) > 0.1
        assert np.max(np.abs(m3-m2)) < 1e-12
        assert np.max(np.abs(m3[np.ix_(ie, ie)]-m1)) < 1e-12
        hole = -sy@np.conjugate(m1m)@sy
        assert np.max(np.abs(m3[np.ix_(ie+2, ie+2)]-hole)) < 1e-12
