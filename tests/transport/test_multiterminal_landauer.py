"""multiterminal.Device.transmission on a perfectly matched chain.

The oracle is the analytic Landauer limit rather than a recorded number:
a ballistic one-dimensional chain whose leads and central region are the
same lattice with the same hopping has exactly one open channel and no
scattering, so its transmission is 1 everywhere inside the band. A device
built through Device.biterminal never got there -- the lead-to-central
coupling came back square (neighbor.parametric_hopping allocated
(len(r2),len(r2)) rows), so Lead.get_selfenergy's dagger(t)@gr@t failed
on the core dimension -- and landauer_matrix itself was still written
against the removed numpy.matrix API (`.I` and elementwise `*`).
"""
import numpy as np
import pytest

from pyqula import geometry, multiterminal, neighbor


def _chain_cell(x):
    """A one-site chain geometry sitting at position x"""
    g = geometry.chain()
    g.r = np.array([[x, 0., 0.]])
    g.r2xyz()
    return g


def _chain_device(ncentral=4, disorder=0.0):
    """Perfect chain: ncentral sites, one-site leads at either end, all
    the hoppings equal by construction (they come from the distances)"""
    gc = geometry.chain().supercell(ncentral) # central part
    xs = gc.r[:, 0]
    d = multiterminal.Device()
    d.biterminal(right_g=_chain_cell(max(xs)+1.), left_g=_chain_cell(min(xs)-1.),
                  central_g=gc, disorder=disorder)
    return d


def test_ballistic_chain_transmits_one_channel_perfectly():
    d = _chain_device()
    for energy in [-1.0, 0.0, 0.5, 1.3]:
        t = d.transmission(energy=energy)[0]
        assert abs(t - 1.) < 1e-3, (energy, t)


def _lead(rs, a1):
    g = geometry.chain().get_supercell(len(rs))
    g.r = np.array(rs, dtype=float)
    g.r2xyz()
    g.a1 = np.array(a1, dtype=float)
    return g


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("bent", [False, True])
def test_a_lead_with_several_sites_goes_on_away_from_the_device(sign, bent):
    """leads with cells of two sites along the transport direction are the
    same perfect chain, whatever the sign of their a1, also when the wire
    bends and the right lead comes back over the central region"""
    if bent:
        rs = [[x, 0, 0] for x in range(9)] + [[8, y, 0] for y in (1, 2, 3)]
        gc = _lead(rs + [[7, 3, 0]], [9, 0, 0])
        right = _lead([[6, 3, 0], [5, 3, 0]], [2*sign, 0, 0])
    else:
        gc = _lead([[x, 0, 0] for x in range(4)], [4, 0, 0])
        right = _lead([[4, 0, 0], [5, 0, 0]], [2*sign, 0, 0])
    left = _lead([[-2, 0, 0], [-1, 0, 0]], [2*sign, 0, 0])
    d = multiterminal.Device()
    d.biterminal(left_g=left, central_g=gc, right_g=right)
    for energy in [0.3, 0.9]:
        assert abs(d.transmission(energy=energy)[0] - 1.) < 1e-3


def test_the_density_of_a_perfect_chain():
    """Each central site has the local density of states of the infinite
    chain, 1/(pi sqrt(4 - E^2))"""
    for energy in [0.3, 1.3]:
        den = multiterminal.central_density(_chain_device(), energy)
        assert np.allclose(den, 1./np.pi/np.sqrt(4. - energy**2), rtol=1e-3)
