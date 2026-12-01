"""The central blocks of a junction carry no broadening.

The i*delta of the Floquet sites, with its lesser part, is a bath. On the
two lead cells it stands for the leads; on a central block, which sits at
the potential of the left lead, it is a third terminal, whose error grows
as delta/c with the coupling c of the contacts (keldyshtk/current.py, the
comment _sink_lesser). A dot between normal leads against the static bias
Landauer reference at a broadening far below delta checks it."""
import numpy as np
from scipy.integrate import quad

from pyqula import geometry
from pyqula import heterostructures
from pyqula.operators import get_electron, get_hole


def _tauz(h):
    return np.array((get_electron(h) - get_hole(h)).todense())


def _static(h, hc, c, V, delta):
    tz = _tauz(h)
    a = h.copy(); a.intra = a.intra + (V/2)*tz
    b = h.copy(); b.intra = b.intra - (V/2)*tz
    x = hc.copy(); x.intra = x.intra + (V/2)*tz # with the left lead
    HT = heterostructures.build(a, b, central=[x])
    HT.set_coupling(c)
    HT.delta = delta
    val, _ = quad(lambda e: HT.didv(energy=e), -abs(V)/2, abs(V)/2,
                  limit=200, epsrel=1e-8)
    return val*np.sign(V)


def test_dot_against_the_static_reference():
    h = geometry.chain().get_hamiltonian()
    h.turn_nambu()
    hc = h.copy()
    hc.intra = hc.intra + 0.05*_tauz(h) # a dot level at 0.05
    HT = heterostructures.build(h.copy(), h.copy(), central=[hc.copy()])
    HT.set_coupling(0.1)
    HT.delta = 1e-3
    I = HT.get_dc_current(0.3, fixed_nmax=3, quadrature="fixed")
    ref = _static(h, hc, 0.1, 0.3, 1e-8) # 0.318335365
    # -7.4e-3 with the bath on every block, -1.4e-3 with the bath on the
    # lead cells only, read at the lead, -4.0e-4 read at the biased bond
    assert abs(I/ref - 1.) < 2e-3
