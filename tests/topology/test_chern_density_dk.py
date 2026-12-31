import numpy as np

from pyqula import geometry
from pyqula import topology


def _haldane():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.05)
    return h


def test_exact_at_removes_the_broadening():
    """The cumulative integral inside the gap depends strongly on delta,
    since the broadening moves curvature of the states above the gap into
    it; closing the path on the real axis with exact_at removes that
    dependence. For this spinless model at nk=12 the broadened plateau is
    0.51 and 0.81 at delta=0.2 and 0.1, and the exact one 1.24 and 1.28
    (for the spinful model it is 2.01 at nk=24 and 1.99 at nk=36, the
    Chern number, at delta=0.1 and 0.05)"""
    h = _haldane()
    out = {}
    for delta in [0.2, 0.1]:
        es = np.arange(-3.5, 0.+1e-9, delta/2) # from below the band to midgap
        out[delta] = topology.chern_density(h, nk=12, delta=delta, es=es,
                                            exact_at=[0.])
    (_, _, csi1, cex1), (_, _, csi2, cex2) = out[0.2], out[0.1]
    assert abs(csi1[-1] - csi2[-1]) > 0.25 # the broadened plateau moves
    assert abs(cex1[0] - cex2[0]) < 0.2*abs(csi1[-1] - csi2[-1])


def test_default_energies_reach_the_chern_number_in_the_gap():
    """With every default the cumulative integral in the middle of the gap is
    the Chern number, up to the curvature that the broadening moves there,
    a few percent, and a coarse list of energies gives the same integral"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    c = h.get_chern(nk=10, write=False)
    es, _, csi = topology.chern_density(h)
    assert abs(np.interp(0., es, csi) - c) < 0.05
    es, _, csi = topology.chern_density(h, es=np.array([-4., -1., 0.]))
    assert abs(csi[-1] - c) < 0.05
