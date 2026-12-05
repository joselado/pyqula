"""A pairing of known range reaches every cell within that range.

add_pairing used to visit the box of geometry.ncells=2 cells, so on the
one-site chain a pairing of the third neighbors (distance 3, the cell 3)
was dropped without a warning. The same pairing on a supercell of three
sites sits in the cell 1 and was kept, so the two descriptions of the same
crystal gave different spectra. A supercell at the momentum kS must have
the spectrum of the unit cell at the three momenta (kS+j)/3 that fold onto
it, whichever cell the pairing was built on.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyqula import geometry


def dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


@pytest.mark.parametrize("mode", ["swave"])
def test_third_neighbor_pairing_of_the_chain(mode):
    M = [[3, 0, 0], [0, 1, 0], [0, 0, 1]]
    h0 = geometry.chain().get_hamiltonian()
    h1 = h0.copy()
    h1.add_pairing(delta=0.2, mode=mode, nn=3) # on the unit cell
    hs = h0.get_supercell(M)
    hs.add_pairing(delta=0.2, mode=mode, nn=3) # on the supercell
    kS = 0.37
    es = eigh(dense(hs.get_hk_gen()([kS, 0., 0.])), eigvals_only=True)
    e0 = np.sort(np.concatenate([eigh(dense(h1.get_hk_gen()(
        [(kS + j)/3., 0., 0.])), eigvals_only=True) for j in range(3)]))
    assert len(es) == len(e0)
    assert np.max(np.abs(es - e0)) < 1e-10


# A pairing given as a callable mode has no range of its own. It was
# evaluated on the box of geometry.ncells=2 cells, so on the one-site chain
# this third-neighbor singlet added no pairing, without a warning. It now
# reaches rcut, 5.0 by default in a periodic system, as a hopping function
# of get_hamiltonian does, and every pair beyond rcut is zero.

def third_neighbor_singlet(r1, r2):
    dr = r1 - r2
    return np.identity(2)*(abs(dr@dr - 9.) < 1e-4)


def bdg_spectrum(h, k):
    return eigh(dense(h.get_hk_gen()(k)), eigvals_only=True)


def normal_state_spectrum(k):
    h0 = geometry.chain().get_hamiltonian()
    h0.setup_nambu_spinor() # the normal state in the Nambu basis
    return bdg_spectrum(h0, k)


def test_a_third_neighbor_callable_is_the_registered_mode():
    h1 = geometry.chain().get_hamiltonian()
    h1.add_pairing(delta=0.2, mode=third_neighbor_singlet)
    h2 = geometry.chain().get_hamiltonian()
    h2.add_pairing(delta=0.2, mode="swave", nn=3)
    for k in [0.13, 0.41]:
        m1 = dense(h1.get_hk_gen()([k, 0., 0.]))
        m2 = dense(h2.get_hk_gen()([k, 0., 0.]))
        assert np.max(np.abs(m1 - m2)) < 1e-12
    k = [0.13, 0., 0.]
    assert np.max(np.abs(bdg_spectrum(h1, k) - normal_state_spectrum(k))) > 1e-3
