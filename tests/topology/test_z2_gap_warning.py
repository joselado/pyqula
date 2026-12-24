"""topology.z2_invariant warns when the gap above the occupied bands
closes somewhere in the Brillouin zone.

At a topological transition the gap closes at a point, the number of
occupied states stays the same, and the flow of the Wannier centers still
returns +1 or -1, which is not meaningful there. The Kane-Mele model with a
sublattice imbalance m closes its gap at K for m = 3 sqrt(3) lambda_SO,
0.45 for add_soc(0.1)."""

import numpy as np

from testutils import with_semiconductor
from pyqula import geometry, topology


def _kane_mele(m):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(tij=[1., 0.])
    h.add_soc(0.1)
    h.add_sublattice_imbalance(m)
    return h


def test_the_closing_is_found_between_the_points_of_the_mesh():
    """K = (1/3,1/3) is not a point of the 25 x 25 mesh; the local
    minimization from the mesh finds the closing"""
    g, scale = topology._min_direct_gap(_kane_mele(0.45), n=25)
    assert g < 1e-8 and scale > 1.
    g, scale = topology._min_direct_gap(_kane_mele(0.44), n=25)
    assert abs(g - 0.02) < 1e-6


def test_the_closing_is_found_next_to_a_wider_valley():
    """A decoupled layer with a small gap at Gamma, 0.1 with a hopping 0.03,
    holds the lowest gaps of the mesh, and hides the closing of the
    Kane-Mele layer at K, which is zero"""
    g, scale = topology._min_direct_gap(with_semiconductor(
        _kane_mele(0.45), 0.1, 0.03))
    assert g < 1e-8
    g, scale = topology._min_direct_gap(with_semiconductor(
        _kane_mele(0.44), 0.1, 0.03))
    assert abs(g - 0.02) < 1e-6
