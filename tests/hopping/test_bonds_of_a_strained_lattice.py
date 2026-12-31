"""The terms on the first neighbors join the sites at distance 1. In a
strained honeycomb lattice only some of the bonds keep that length"""
import numpy as np
import pytest

from pyqula import geometry, specialgeometry


def test_a_term_on_a_part_of_the_bonds_is_refused():
    """With a strain of 0.3 percent every bond is a first neighbor, and the
    gap of the Haldane coupling is 9 t2. With 3 percent it would close,
    since two of the three bonds of each site are not counted. The twist of
    a bilayer, with its layers closer than a bond or slightly farther, does
    not change the bonds of each layer"""
    def lattice(s):
        g = geometry.honeycomb_lattice()
        g.add_strain(s)
        return g.get_hamiltonian(has_spin=False, tij=lambda r1, r2:
            1.*(0.9 < np.linalg.norm(r1 - r2) < 1.1))
    h = lattice(0.003)
    h.add_haldane(0.05)
    assert abs(h.get_gap() - 0.45) < 1e-3
    for add in (lambda h: h.add_haldane(0.05), lambda h: h.add_rashba(0.1),
                lambda h: h.add_pairing(mode="extended_swave", delta=0.1),
                lambda h: h.get_operator("valley")):
        with pytest.raises(ValueError, match="only a part of its bonds"):
            add(lattice(0.03))
    for dz in (0.9, 1.1):
        g = specialgeometry.twisted_bilayer(m0=2, dz=dz)
        h = g.get_hamiltonian(has_spin=False)
        h.add_haldane(0.05)
        assert abs(h.get_gap() - 0.45) < 1e-6
