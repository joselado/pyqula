"""topology.z2_invariant warns when the gap above the occupied bands
closes somewhere in the Brillouin zone.

At a topological transition the gap closes at a point, the number of
occupied states stays the same, and the flow of the Wannier centers still
returns +1 or -1, which is not meaningful there. The Kane-Mele model with a
sublattice imbalance m closes its gap at K for m = 3 sqrt(3) lambda_SO,
0.45 for add_soc(0.1)."""
import warnings

import numpy as np
import pytest

from pyqula import geometry, topology


def _kane_mele(m):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(tij=[1., 0.])
    h.add_soc(0.1)
    h.add_sublattice_imbalance(m)
    return h


def test_warns_at_the_transition():
    with pytest.warns(UserWarning, match="gap above the occupied bands closes"):
        topology.z2_invariant(_kane_mele(0.45), nk=20, nt=20, write=False)


@pytest.mark.parametrize("m,z2", [(0.1, -1), (0.449, None), (0.65, 1)])
def test_no_warning_with_a_gap(m, z2):
    """a gap of 2e-3 next to the transition is still a gap, and does not
    warn; resolving its invariant needs a finer flow than this one, so only
    the gapped cases far from it check the value"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = topology.z2_invariant(_kane_mele(m), nk=40, nt=40, write=False)
    if z2 is not None: assert z == z2


def test_the_closing_is_found_between_the_points_of_the_mesh():
    """K = (1/3,1/3) is not a point of the 25 x 25 mesh; the local
    minimization from the mesh finds the closing"""
    g, scale = topology._min_direct_gap(_kane_mele(0.45), n=25)
    assert g < 1e-8 and scale > 1.
    g, scale = topology._min_direct_gap(_kane_mele(0.44), n=25)
    assert abs(g - 0.02) < 1e-6
