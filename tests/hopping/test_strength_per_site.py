import numpy as np

from pyqula import geometry


def test_one_strength_per_site_is_the_same_crystal_in_a_supercell():
    """The spin-orbit couplings take one strength per site, averaged over the
    two ends of each bond. H(k) is Hermitian, and the 2x2 supercell with the
    same strengths has the bands of the unit cell at the folded momenta"""
    g = geometry.honeycomb_lattice()
    gs = g.get_supercell(2)
    v = np.array([0.1, 0.3])  # on the A and on the B site
    k0 = np.array([0.13, 0.37, 0.])
    for name in ("add_rashba", "add_kane_mele", "add_haldane",
                 "add_anti_kane_mele"):
        h, hs = g.get_hamiltonian(), gs.get_hamiltonian()
        getattr(h, name)(v)
        getattr(hs, name)(v[gs.supercell_primal_index])
        hk = h.get_hk_gen()
        e = []
        for q in ([0., 0., 0.], [.5, 0., 0.], [0., .5, 0.], [.5, .5, 0.]):
            m = np.array(hk(k0 + q))
            assert np.max(np.abs(m - m.conj().T)) < 1e-12
            e.append(np.linalg.eigvalsh(m))
        es = np.linalg.eigvalsh(np.array(hs.get_hk_gen()(2*k0)))
        assert np.max(np.abs(es - np.sort(np.concatenate(e)))) < 1e-10
