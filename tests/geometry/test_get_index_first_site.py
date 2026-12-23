"""`get_index` used to reject index 0, reporting the first site of the cell
as "not found"."""
import numpy as np
import pytest

from pyqula import geometry


def test_sublattice_resolved_pairing_covers_both_sublattices():
    """swaveA/swaveB place an s-wave amplitude on one sublattice only. They
    resolve the site through get_index, so the site at index 0 was read as
    None and skipped: swaveA (whose sublattice is exactly that site on a
    honeycomb cell) was identically zero everywhere, and swaveB covered
    only half of what it should."""
    # go through the Hamiltonian, so that pyqula.sctk.pairing is reached
    # the way the library reaches it (importing it first is circular)
    geometry.honeycomb_lattice().get_hamiltonian()
    from pyqula.sctk.pairing import swaveA, swaveB
    g = geometry.honeycomb_lattice()
    a = [np.max(np.abs(swaveA(g, r, r))) for r in g.r]
    b = [np.max(np.abs(swaveB(g, r, r))) for r in g.r]
    # each site carries exactly one of the two, and neither is empty
    assert sum(a) > 0 and sum(b) > 0
    for (ai, bi) in zip(a, b):
        assert abs(ai + bi - 1.0) < 1e-12, (a, b)
    # and they select opposite sublattices
    assert not np.allclose(a, b)


def test_remove_takes_any_list_of_sites():
    """g.remove(i) leaves out the sites asked for, given as a list, a tuple,
    an array or a range, and counted from the end when they are negative"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    for i in ([0, 1], (0, 1), np.array([0, 1]), range(2), [-8, -7]):
        assert np.max(np.abs(g.remove(i).r - g.r[2:])) < 1e-12
    assert np.max(np.abs(g.remove(-1).r - g.r[:-1])) < 1e-12
    with pytest.raises(IndexError):
        g.remove(8)
