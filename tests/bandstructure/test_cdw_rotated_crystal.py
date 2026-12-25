import numpy as np
import pytest

from pyqula import geometry
from pyqula.specialhamiltonian import NbSe2


def test_the_charge_density_wave_turns_with_the_crystal():
    """The 3x3 charge density wave of a monolayer has the same onsite
    energies when the whole crystal is rotated, three sites each of three
    values, and a cell without the 3x3 period cannot hold it"""
    def onsite(angle):
        g = geometry.triangular_lattice().get_supercell(3).rotate(angle)
        h = NbSe2(cdw=0.3, g=g, write=False)
        e = np.sort(np.real(np.diag(np.array(h.intra))))
        return e - np.mean(e)
    e = onsite(0.)
    assert np.max(np.ptp(e.reshape(3, 3), axis=1)) < 1e-8 < np.ptp(e)
    assert np.max(np.abs(e - onsite(30.))) < 1e-8
    with pytest.raises(ValueError, match="3x3"):
        NbSe2(cdw=0.3, g=geometry.triangular_lattice().get_supercell(2),
              write=False)


def test_the_charge_density_wave_does_not_depend_on_the_cell():
    """The same crystal written with a sheared 3x3 cell, or with the origin
    moved, has the same three onsite energies on three sites each"""
    def onsite(M, shift):
        g = geometry.triangular_lattice().get_supercell(M)
        g.r = g.r + np.array(shift)
        g.r2xyz()
        h = NbSe2(cdw=0.3, g=g, write=False)
        e = np.sort(np.real(np.diag(np.array(h.intra))))
        return e - np.mean(e)
    e = onsite(3, [0., 0., 0.])
    assert np.max(np.abs(e - onsite([[3, 0], [9, 3]], [0., 0., 0.]))) < 1e-8
    assert np.max(np.abs(e - onsite(3, [3., 1., 0.]))) < 1e-8
