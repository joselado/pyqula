import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import localspinchi, rpa, spinchi

# A Hamiltonian that depends on the spin along one direction n, a Zeeman
# field along n, conserves the spin along n. chitk.localspinchi then
# builds the bubble on its collinear route in the spin frame where n is
# the z axis and rotates the response back, so the cost does not depend on
# the direction of the field. The result must be the one of the general
# route and of chitk.chiAB for a direction that is not an axis, bare,
# dressed with a vertex that tells the components apart, for the local
# response and for chi^{+-}. A Hamiltonian with two spin directions must
# still take the general route.

ES = np.linspace(-1., 3., 7)
FIELD = [0.2, -0.1, 0.25] # not along an axis, not in a coordinate plane
Q = [0.13, 0.31, 0.]


def honeycomb(field=None):
    g = geometry.honeycomb_lattice().get_supercell((2, 1))
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.3) # away from half filling
    if field is not None: h.add_zeeman(field)
    return h


def general_route(h, q, nk=6, delta=0.05, T=None, energies=ES):
    """The response of the spinful route in the basis of h, which every
    Hamiltonian can take"""
    energies, delta, T, sites, route, frame = localspinchi._arguments(h, energies,
            delta, T, None)
    return localspinchi._bubble_at_q(h, localspinchi._SPINFUL,
            np.array(q, dtype=np.float64), energies, nk, delta, T, sites)


@pytest.mark.parametrize("q", [Q])
@pytest.mark.parametrize("T", [0.3])
def test_field_off_z_agrees_with_the_general_route(q, T):
    h = honeycomb(FIELD)
    kw = dict(q=q, energies=ES, delta=0.05, nk=6, T=T)
    out = localspinchi.bare_spin_chi(h, **kw)[1]
    ref = rpa.chi_ops_RPA(h, ops=spinchi._full_spin_operators(h), V=None,
                          **kw)[1]
    assert np.max(np.abs(ref)) > 0.1
    assert np.allclose(out, ref, atol=1e-12)
    assert np.allclose(out, general_route(h, q, T=T), atol=1e-12)
    # the field mixes z with x and y in the lab
    m = len(h.geometry.r)
    assert np.max(np.abs(out[:, :2*m, 2*m:])) > 1e-3
