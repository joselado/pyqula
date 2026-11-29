"""The factor of a supercell: a whole number given as a float is that
integer, a cell of N unit cells exists for every whole N, and a factor
whose square is not whole is refused."""
import numpy as np
import pytest

from pyqula import geometry


def spectrum(h, k):
    hk = h.get_hk_gen()(k)
    if hasattr(hk, "toarray"): hk = hk.toarray()  # sparse by default
    return np.linalg.eigvalsh(np.asarray(hk))


def sorted_positions(g):
    return g.r[np.lexsort(np.round(g.r, 6).T)]


@pytest.mark.parametrize("name,factor,whole", [
    ("chain", 3.0, 3), ("chain", np.float64(4.0), 4),
    ("honeycomb_lattice", 7.0, 7), ("honeycomb_lattice", np.sqrt(49), 7),
    ("honeycomb_lattice", (2.0, 3.0), (2, 3)),
    ("cubic_lattice", 2.0, 2)])
def test_whole_float_factor_is_the_integer_supercell(name, factor, whole):
    g0 = getattr(geometry, name)()
    gf, gi = g0.get_supercell(factor), g0.get_supercell(whole)
    assert np.allclose(sorted_positions(gf), sorted_positions(gi))
    h0 = g0.get_hamiltonian(has_spin=False)
    hf, hi = h0.get_supercell(factor), h0.get_supercell(whole)
    k = [0.17, 0.29, 0.41][0:g0.dimensionality] + [0.]*(3 - g0.dimensionality)
    assert np.allclose(spectrum(hf, k), spectrum(hi, k))


@pytest.mark.parametrize("name", ["honeycomb_lattice", "square_lattice",
                                  "triangular_lattice"])
@pytest.mark.parametrize("N", [52, 53, 101])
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


@pytest.mark.parametrize("factor", [1.5, np.sqrt(2.5)])
def test_factor_whose_square_is_not_whole_is_refused(factor):
    g0 = geometry.honeycomb_lattice()
    for obj in (g0, g0.get_hamiltonian(has_spin=False)):
        with pytest.raises(ValueError, match="whole number of unit cells"):
            obj.get_supercell(factor)


def test_non_integer_factor_is_refused_in_1d():
    g0 = geometry.chain()
    with pytest.raises(NotImplementedError, match="whole number"):
        g0.get_supercell(2.5)
