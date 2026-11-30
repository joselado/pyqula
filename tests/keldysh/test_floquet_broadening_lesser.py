"""The broadening i*delta of the Floquet sites is an equilibrium bath.

Every Floquet site carries (e + i*delta) in its inverse Green's function.
Without a lesser part that is an empty bath: occupied states leak into it
at O(delta) per occupied sideband, and the current read at the left lead
takes the leak (keldyshtk/current.py, the comment _sink_lesser). Two exact
statements catch it. A normal junction has electrons and holes that do not
mix, so only one pair of sidebands has different occupations, and the
current cannot depend on nmax once nmax >= 1. An insulating junction
biased inside its gap carries no current at delta -> 0, and never a
current against the bias."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.operators import get_electron, get_hole


def _tauz(h):
    return np.array((get_electron(h) - get_hole(h)).todense())


def _normal_chain():
    h = geometry.chain().get_hamiltonian()
    h.turn_nambu()
    return h


def test_normal_junction_does_not_depend_on_nmax():
    h = _normal_chain()
    HT = heterostructures.build(h.copy(), h.copy())
    HT.set_coupling(0.6)
    HT.delta = 1e-3
    I = [HT.get_dc_current(0.3, fixed_nmax=n, quadrature="fixed")
         for n in (1, 4, 12)]
    # 4.6283e-1, 4.6286e-1, 4.6211e-1 before, a drift of 1.6e-3
    assert max(I) - min(I) < 1e-12*abs(I[0])


def test_central_region_does_not_depend_on_nmax():
    """the dense Floquet inversion of a junction with a detuned dot"""
    h = _normal_chain()
    hc = h.copy()
    hc.intra = hc.intra + 0.5*_tauz(h)
    HT = heterostructures.build(h.copy(), h.copy(), central=[hc])
    HT.set_coupling(0.6)
    HT.delta = 1e-3
    I = [HT.get_dc_current(0.3, fixed_nmax=n, quadrature="fixed")
         for n in (1, 6)]
    assert abs(I[1] - I[0]) < 1e-12*abs(I[0])


@pytest.mark.parametrize("voltage", [0.3, -0.3])
def test_insulating_junction_has_no_current_against_the_bias(voltage):
    """two-site cell with onsite +-0.3, a gap of 0.6 around zero, biased
    by 0.3 inside it"""
    g = geometry.chain(2)
    h = g.get_hamiltonian()
    h.add_onsite(lambda r: 0.3*np.sign(r[0]))
    h.turn_nambu()
    HT = heterostructures.build(h.copy(), h.copy())
    HT.set_coupling(0.6)
    out = []
    for delta in (1e-3, 1e-4):
        HT.delta = delta
        out.append(HT.get_dc_current(voltage, fixed_nmax=4,
                                     quadrature="fixed"))
    # before: -1.1e-3 and -1.1e-4 at V=+0.3, of order delta and of the
    # sign opposite to the bias; now 4e-6 and 4e-8, of order delta^2
    assert all(I*voltage >= 0. for I in out)
    assert abs(out[1]) < 3e-2*abs(out[0])
