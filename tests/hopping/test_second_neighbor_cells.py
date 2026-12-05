"""The Kane-Mele and Haldane couplings of a multicell Hamiltonian reach
every cell a second neighbor sits in, whatever the choice of the cell.

The sheared cell a1' = a1, a2' = a2 + 6 a1 of the honeycomb lattice is the
same crystal with the same two sites (M has determinant 1), so at a
momentum kS its spectrum must be the one of the unit cell at M^-1 kS. Its
second neighbors sit in cells as far as (-6,1), and the couplings were
built on a fixed box of cells, two cells for Kane-Mele and int(10/|a1|)=5
for Haldane, so 4 and 2 of the 6 second-neighbor bonds were lost.
"""

import numpy as np
from scipy.linalg import eigh

from pyqula import geometry


SHEAR6 = [[1, 0, 0], [6, 1, 0], [0, 0, 1]]


def dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def same_spectrum(h1, hs, M, kS=(0.13, 0.37, 0.)):
    kS = np.array(kS)
    p = np.linalg.inv(np.array(M, dtype=float))@kS # the momentum of h1
    e1 = eigh(dense(h1.get_hk_gen()(p)), eigvals_only=True)
    es = eigh(dense(hs.get_hk_gen()(kS)), eigvals_only=True)
    assert len(e1) == len(es)
    return np.max(np.abs(e1 - es))


def sheared(h0):
    """The multicell Hamiltonian h0 written in the cell a1' = a1,
    a2' = a2 + 6 a1: the sites do not move, and the hopping towards the
    cell n1 a1 + n2 a2 goes to the cell (n1 - 6 n2, n2), the row n M^-1.
    This is built by hand, since h.get_supercell(M) looks for the sites
    only within |det M| cells and does not find them for this M"""
    hs = h0.copy()
    g = hs.geometry
    g.a2 = g.a2 + 6.*g.a1
    for t in hs.hopping:
        n1, n2 = int(round(t.dir[0])), int(round(t.dir[1]))
        t.dir = np.array([n1 - 6*n2, n2, 0])
    return hs


def test_kane_mele_on_a_sheared_cell():
    h0 = geometry.honeycomb_lattice().get_hamiltonian()
    h0.add_sublattice_imbalance(0.2)
    h0.turn_multicell()
    h1 = h0.copy()
    h1.add_kane_mele(0.05) # on the unit cell
    hs = sheared(h0) # the same sites, the cell a2 + 6 a1
    hs.add_kane_mele(0.05) # on the sheared cell
    assert same_spectrum(h1, hs, SHEAR6) < 1e-10
