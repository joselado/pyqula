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
