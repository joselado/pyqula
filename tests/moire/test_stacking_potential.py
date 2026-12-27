import numpy as np

from pyqula import potentials, specialgeometry


def test_the_stacking_potential_has_the_period_of_the_moire():
    """The potential is the same after a lattice vector, on the sites and
    between them, and on the 3x3 supercell it is the one of the primitive
    cell, repeated"""
    g = specialgeometry.twisted_bilayer(2)
    f = potentials.stacking_potential(g)
    v = np.array([f(r) for r in g.r])
    assert np.ptp(v) > 0.5
    middle = (g.r[1:] + g.r[:-1])/2.
    for a in (g.a1, g.a2, g.a1 - 2*g.a2):
        assert np.allclose(v, [f(r + a) for r in g.r])
        assert np.allclose([f(r) for r in middle], [f(r + a) for r in middle])
    gs = g.get_supercell(3)
    assert np.allclose([f(r) for r in gs.r], v[gs.supercell_primal_index])
    fs = potentials.stacking_potential(gs) # the same from the supercell
    assert np.allclose([fs(r) for r in gs.r], v[gs.supercell_primal_index])
