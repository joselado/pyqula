"""The factor of a supercell: a whole number given as a float is that
integer, a cell of N unit cells exists for every whole N, and a factor
whose square is not whole is refused."""
import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("name", ["honeycomb_lattice"])
@pytest.mark.parametrize("N", [53])
def test_cell_of_N_unit_cells_beyond_the_default_window(name, N):
    """a cell of N unit cells always exists; it is found compact, with
    lattice vectors of about sqrt(N) primitive lengths"""
    g0 = getattr(geometry, name)()
    g = g0.get_supercell(np.sqrt(N))
    assert len(g.r) == N*len(g0.r)
    area0 = abs(np.cross(g0.a1, g0.a2)[2])
    assert abs(abs(np.cross(g.a1, g.a2)[2]) - N*area0) < 1e-6*N*area0
    a = np.linalg.norm(g0.a1)
    for v in (g.a1, g.a2):
        assert np.linalg.norm(v) < 1.3*np.sqrt(N)*a
    # every site is distinct
    d = np.linalg.norm(g.r[:, None, :] - g.r[None, :, :], axis=2)
    assert np.min(d + np.eye(len(g.r))) > 1e-3


@pytest.mark.parametrize("factor", [1.5])
def test_factor_whose_square_is_not_whole_is_refused(factor):
    g0 = geometry.honeycomb_lattice()
    for obj in (g0, g0.get_hamiltonian(has_spin=False)):
        with pytest.raises(ValueError, match="whole number of unit cells"):
            obj.get_supercell(factor)
