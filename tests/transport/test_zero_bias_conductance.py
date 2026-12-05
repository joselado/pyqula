import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.greentk.rg import (green_renormalization_python,
                               green_renormalization_jit,
                               green_renormalization_jit_batch)


def _chain_lead():
    return geometry.chain().get_hamiltonian()


def _junction(hr):
    ht = heterostructures.build(_chain_lead(), hr)
    ht.set_coupling(1.0)
    return ht


@pytest.mark.parametrize("delta", [1e-12])
def test_surface_green_function_of_a_chain_at_the_band_centre(delta):
    """The retarded surface Green's function of a semi-infinite chain with
    t=1 at E=0 is exactly -i/t, for any broadening. E=0 is the worst case
    for the Sancho-Rubio decimation -- it has to invert e-intra=i*delta at
    the very first step -- and at small delta the decimation converges to a
    wrong fixed point (-8932j at delta=1e-12), which is why the result is
    checked against its own Dyson equation and repaired."""
    intra = np.array([[0.+0j]])
    inter = np.array([[1.+0j]])
    for f in [green_renormalization_python, green_renormalization_jit]:
        _, gs = f(intra, inter, energy=0.0, delta=delta)
        assert abs(gs[0, 0] - (-1j)) < 1e-3, (f, delta, gs)
    _, gsb = green_renormalization_jit_batch(intra, inter, np.array([0.0]),
                                             delta=delta)
    assert abs(gsb[0, 0, 0] - (-1j)) < 1e-3


def test_normal_junction_zero_bias_conductance_is_the_landauer_value():
    """A perfectly transparent junction between two identical normal 1D
    leads transmits both spin channels perfectly: G = 2 at every in-band
    energy, zero bias included. Zero bias used to return 0."""
    ht = _junction(_chain_lead())
    for e in [0.0, 1e-9, 1e-6, 1e-3, 0.5]:
        assert abs(ht.didv(energy=e) - 2.0) < 1e-3, e


@pytest.mark.parametrize("c", [0.5])
def test_andreev_conductance_through_a_barrier_follows_beenakker(c):
    """At zero bias a single spin-degenerate channel of normal transmission
    T gives G_NS = 4 T^2/(2-T)^2 (Beenakker), against G_N = 2T. The formula
    neglects corrections of order Delta over the bandwidth, and so does the
    tolerance: the deviation is 9e-4 at Delta=1e-3 and 9e-3 at 1e-2"""
    hn = heterostructures.build(_chain_lead(), _chain_lead())
    hn.set_coupling(c)
    T = hn.didv(energy=0.0)/2.
    assert abs(T - 4*c**2/(1+c**2)**2) < 1e-6
    hs = _chain_lead()
    hs.add_swave(1e-3)
    ht = heterostructures.build(_chain_lead(), hs)
    ht.set_coupling(c)
    ref = 4*T**2/(2-T)**2
    assert abs(ht.didv(energy=0.0) - ref) < 2e-3*ref
