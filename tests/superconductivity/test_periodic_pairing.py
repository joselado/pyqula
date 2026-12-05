import pytest

from pyqula import geometry

# add_pairing evaluates the bond from site i of the cell to site j of the
# cell at R, and the same bond seen from its other end (site j of the cell
# to site i of the cell at -R), at two positions a lattice vector apart. A
# d-vector or an amplitude given as a function of position that is not
# periodic with the lattice gave them two different values, and the BdG
# matrix it built broke Fermi antisymmetry across cells without saying so:
# the part that breaks it only adds a constant to the many-body
# Hamiltonian, and yet it shows up in the spectrum and the non-unitarity.


def test_non_periodic_d_is_refused_before_h_is_touched():
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="periodic with the lattice"):
        h.add_pairing(delta=0.3, mode="pwave", d=lambda r: [1., 1j*r[0], 0.])
    assert not h.has_eh # refused before turn_nambu
