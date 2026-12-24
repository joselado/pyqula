"""The dc current of a junction of normal leads written without the
electron-hole basis, against the Landauer current of the junction whose
leads and central region are shifted by the voltage. A finite voltage
needs no Floquet problem there, since a rigid shift is a gauge choice."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk.localprobe import LocalProbe


def _junction(has_spin, V=0.):
    """A detuned central cell between two leads, the left lead and the cell
    at the energy V/2 and the right lead at -V/2. The spinful one has
    Rashba coupling and a tilted exchange, and the spinless one a complex
    hopping"""
    h = geometry.chain().get_hamiltonian(has_spin=has_spin)
    if has_spin:
        h.add_rashba(0.3)
        h.add_exchange([0.2, 0.3, -0.1])
    else: h.inter = h.inter*np.exp(0.4j)
    hc = h.copy(); hc.add_onsite(0.5 + V/2)
    hl = h.copy(); hl.add_onsite(V/2)
    hr = h.copy(); hr.add_onsite(0.2 - V/2)
    ht = heterostructures.build(hl, hr, central=[hc])
    ht.set_coupling(0.4)
    ht.delta = 1e-5
    return ht


def _landauer_current(ht, V):
    x, w = np.polynomial.legendre.leggauss(24)
    return np.sum([V/2*wi*ht.landauer(energy=V/2*xi) for (xi, wi) in zip(x, w)])


@pytest.mark.parametrize("has_spin", [True, False])
def test_dc_current_of_normal_leads(has_spin):
    V = 0.4
    I = _junction(has_spin).get_dc_current(V, nmax=2, nmax_max=8)
    Iref = _landauer_current(_junction(has_spin, V), V)
    assert np.isclose(I, Iref, rtol=2e-3), (I, Iref)


def test_a_normal_probe_on_a_normal_sample():
    """The current of a spinless probe is half the one of the same probe
    written on the two spins of the electron-hole basis"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    hn = h.copy(); hn.turn_nambu()
    I, In = [LocalProbe(hi, T=0.4, i=1, delta=1e-3).get_dc_current(0.5,
                    nmax=2, nmax_max=6) for hi in (h, hn)]
    assert abs(I)>1e-2 and np.isclose(2*I, In, rtol=1e-8), (I, In)
