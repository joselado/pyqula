"""A Hamiltonian read from the hopping file of Wannier90 has every hopping of
the file, and its supercell has the bands of the unit cell folded, with one
site per orbital."""
import numpy as np

from pyqula import wannier

WIN = """begin unit_cell_cart
ang
3.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 9.0
end unit_cell_cart
begin atoms_frac
Se 0.1 0.0 0.0
Nb 0.4 0.3 0.0
end atoms_frac
begin projections
Se:px
Nb:dz2
end projections
"""


def test_the_bands_of_a_file_with_hoppings_beyond_the_first_cells():
    rng = np.random.default_rng(0)
    m0 = rng.normal(size=(2, 2))
    hoppings = {(0, 0): m0 + m0.T}
    for d in ((1, 0), (0, 1), (1, -1), (2, 0), (1, -3)):
        m = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
        hoppings[d] = m
        hoppings[(-d[0], -d[1])] = m.conj().T
    with open("wannier.win", "w") as f: f.write(WIN)
    with open("hr.dat", "w") as f:
        for d, m in hoppings.items():
            for (i, j), t in np.ndenumerate(m):
                f.write("%d %d 0 %d %d %.10f %.10f\n"%(
                    *d, i + 1, j + 1, np.real(t), np.imag(t)))
    def bands(k): # from the hoppings, by hand
        return np.linalg.eigvalsh(sum(
            m*np.exp(2j*np.pi*np.dot(d, k)) for d, m in hoppings.items()))
    k = np.array([0.13, 0.27])
    h = wannier.read_hamiltonian("hr.dat")
    assert np.allclose(np.linalg.eigvalsh(h.get_hk_gen()([*k, 0.])), bands(k), atol=1e-8)
    h = wannier.read_supercell_hamiltonian("hr.dat", nsuper=2)
    folded = [bands((k + np.array([i, j]))/2.) for i in range(2) for j in range(2)]
    assert np.allclose(np.linalg.eigvalsh(h.get_hk_gen()([*k, 0.])),
                       np.sort(np.ravel(folded)), atol=1e-8)
    assert len(h.geometry.r) == h.intra.shape[0] == 8
