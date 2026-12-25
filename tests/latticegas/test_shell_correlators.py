"""get_nnc averages the density fluctuations over the pairs of each
neighbor shell. It finds the pairs with one KD-tree search; here it is
checked against the double loop over every pair of sites, shell by shell
(correlator.get_nnci_jit)."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.latticegas import LatticeGas
from pyqula.statphystk import correlator


def _double_loop(g, den, n):
    """The shell correlators from the double loop over all the pairs"""
    g0 = g.copy() ; g0.dimensionality = 0
    ds = g0.neighbor_distances(n=n)
    ri = g0.r
    if g.dimensionality > 0: # the periodic replicas of the cell
        rj = g.multireplicas(1)
        denj = np.concatenate([den for i in range(len(rj)//len(den))])
    else: rj, denj = ri, den
    return np.array([correlator.get_nnci_jit(ri, rj, den, denj, d, 1e-3)
                     for d in ds])


@pytest.mark.parametrize("periodic", [True])
def test_shell_correlators_are_the_double_loop_over_the_pairs(periodic):
    g = geometry.triangular_lattice().get_supercell(6) # 36 sites
    if not periodic: g.dimensionality = 0
    den = np.random.default_rng(2).random(len(g.r))
    x, y = correlator.get_nnc(g, den, n=8)
    ref = _double_loop(g, den, 8)
    assert len(y) == len(ref) == 8
    assert np.max(np.abs(y - ref)) < 1e-14
    assert np.max(np.abs(ref)) > 1e-3 # not a trivial zero


@pytest.mark.parametrize("cell", [(12, 12), (2, 7)])
def test_correlator_of_every_shell_of_a_square_lattice(cell):
    """Ten shells of a square lattice with a periodic random occupation, by
    hand: the shells are the distances of the integer vectors, and the
    correlator is the average of dn(r) dn(r+R) over the sites of the cell
    and the vectors R of the shell. In the narrow cell the last shells
    reach beyond the first periodic image"""
    (n1, n2) = cell
    lg = LatticeGas(geometry.square_lattice().get_supercell(cell),
                    filling=0.5)
    den = np.random.default_rng(3).random(n1*n2)
    lg.den = den
    (x, y) = lg.get_correlator(n=10)
    r = np.round(lg.geometry.r-lg.geometry.r[0]).astype(int)
    grid = np.zeros(cell)
    grid[r[:, 0] % n1, r[:, 1] % n2] = den-np.mean(den)
    vs = [(i, j) for i in range(-12, 13) for j in range(-12, 13)]
    # the distances found between two sites of the cell
    ds = sorted(set(i*i+j*j for i in range(n1) for j in range(n2)))[1:11]
    assert len(x) == 10 and np.allclose(x, np.sqrt(ds), atol=1e-5)
    ref = [np.mean([np.mean(grid*np.roll(grid, v, axis=(0, 1)))
                    for v in vs if v[0]**2+v[1]**2 == d]) for d in ds]
    assert np.allclose(y, ref, atol=1e-12)
    assert np.max(np.abs(ref)) > 1e-3


def test_the_correlator_of_rounded_positions():
    """The rounding of the positions does not split the shells: the
    correlators are those of the perfect lattice"""
    g = geometry.triangular_lattice().get_supercell(6)
    g.dimensionality = 0
    den = np.random.default_rng(2).random(len(g.r))
    x0, y0 = correlator.get_nnc(g, den, n=8)
    g.r = np.round(g.r, 4)
    g.r2xyz()
    x, y = correlator.get_nnc(g, den, n=8)
    assert np.max(np.abs(x - x0)) < 1e-3
    assert np.max(np.abs(y - y0)) < 1e-12
