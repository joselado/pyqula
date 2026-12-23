"""A coupling that is a function of the position belongs to a bond, and a bond
that leaves the unit cell is stored twice, in the hopping to the cell d and in
the one to -d. Both must hold the same value, so a domain wall written with the
positions of one cell gives a Hermitian Hamiltonian, and the multicell and the
single-cell storages, which keep both hoppings and one of them, have the same
energy.
"""

import numpy as np
import pytest

from pyqula import geometry

G = geometry.honeycomb_lattice().get_supercell((4, 1))
X0 = np.mean(G.r[:, 0])


def wall(r):
    return 0.1*np.sign(r[0] - X0 - 0.01)


TERMS = {
    "haldane": lambda h: h.add_haldane(wall),
    "anti_kane_mele": lambda h: h.add_anti_kane_mele(wall),
    "kane_mele": lambda h: h.add_kane_mele(wall),
    "rashba": lambda h: h.add_rashba(wall),
    "strain": lambda h: h.add_strain(lambda r: 1. + 2*wall(r)),
    "non_uniform": lambda h: h.add_strain(lambda r, dr: 1. + 2*wall(r),
                                          mode="non_uniform"),
}


@pytest.mark.parametrize("name", sorted(TERMS))
def test_a_domain_wall_in_a_cell_is_hermitian(name):
    h = G.get_hamiltonian()
    h2 = h.get_no_multicell()
    h.turn_multicell()
    for h0 in (h, h2):
        TERMS[name](h0)
    m = np.asarray(h.get_dense().get_hk_gen()([0.13, 0.37, 0.]))
    assert np.max(np.abs(m - m.conj().T)) < 1e-12
    e, e2 = [h0.get_total_energy(nk=4) for h0 in (h, h2)]
    assert abs(e - e2) < 1e-9


def test_strain_reads_the_middle_of_the_bond():
    """The chain of three sites at x=-1, 0, 1 has one bond across the
    boundary, the one drawn from x=1 to x=2"""
    h = geometry.chain().get_supercell(3).get_hamiltonian(has_spin=False)
    assert np.max(np.abs(h.geometry.r[:, 0] - np.array([-1., 0., 1.]))) < 1e-10
    h.add_strain(lambda r: 2. + r[0])
    hops = h.get_dense().get_dict()
    assert abs(abs(hops[(1, 0, 0)][2, 0]) - 3.5) < 1e-10
    assert abs(abs(hops[(-1, 0, 0)][0, 2]) - 3.5) < 1e-10
