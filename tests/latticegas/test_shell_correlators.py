"""get_nnc averages the density fluctuations over the pairs of each
neighbor shell. It finds the pairs with one KD-tree search; here it is
checked against the double loop over every pair of sites, shell by shell
(correlator.get_nnci_jit)."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.statphystk import correlator


def _double_loop(g, den, n):
    """The shell correlators from the double loop over all the pairs"""
    g0 = g.copy() ; g0.dimensionality = 0
    ds = g0.neighbor_distances()[0:n]
    ri = g0.r
    if g.dimensionality > 0: # the periodic replicas of the cell
        rj = g.multireplicas(1)
        denj = np.concatenate([den for i in range(len(rj)//len(den))])
    else: rj, denj = ri, den
    return np.array([correlator.get_nnci_jit(ri, rj, den, denj, d, 1e-3)
                     for d in ds])


@pytest.mark.parametrize("periodic", [True, False])
def test_shell_correlators_are_the_double_loop_over_the_pairs(periodic):
    g = geometry.triangular_lattice().get_supercell(6) # 36 sites
    if not periodic: g.dimensionality = 0
    den = np.random.default_rng(2).random(len(g.r))
    x, y = correlator.get_nnc(g, den, n=8) # as many shells as there are
    ref = _double_loop(g, den, 8)
    assert len(y) == len(ref) >= 3
    assert np.max(np.abs(y - ref)) < 1e-14
    assert np.max(np.abs(ref)) > 1e-3 # not a trivial zero
