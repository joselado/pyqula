import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.keldyshtk import current as keldysh_current
from pyqula.transporttk import didv as didv_mod

# Deliberately cheap settings (as in tests/keldysh/test_selfenergy_aaa.py and
# the decay_constant_keldysh example): these tests are about the SHARING
# plumbing (how many times build_selfenergy_aaa is called, and whether every
# sub-call in a sweep sees the same interpolant), not about physical
# convergence, so a small nmax_max keeps them fast. selfenergy_method="aaa"
# is required explicitly since dc_current's default is now "direct" (see
# its own docstring for the accuracy gap that made AAA opt-in only) --
# these tests specifically exercise the AAA-sharing path.
_CHEAP = dict(nmax=2, nmax_max=6, tol=1e-2, selfenergy_method="aaa")


def _sc_junction(delta=0.3, transparency=0.3):
    """Two-lead heterostructure with both leads genuinely superconducting
    -- the case that routes through the Floquet-Keldysh path these sharing
    fixes target (see transporttk.didv._both_leads_superconducting)."""
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h1.add_swave(delta)
    h2 = g.get_hamiltonian(); h2.add_swave(delta)
    HT = heterostructures.build(h1, h2)
    HT.set_coupling(transparency)
    HT.delta = 1e-4
    return HT


def _normal_junction(transparency=0.3):
    """Plain normal-normal junction: didv's "auto" method picks "smatrix",
    never Keldysh, so no self-energy interpolant should ever be built for
    it -- the common case these sharing fixes must leave untouched."""
    g = geometry.chain()
    h1 = g.get_hamiltonian()
    h2 = g.get_hamiltonian()
    HT = heterostructures.build(h1, h2)
    HT.set_coupling(transparency)
    HT.delta = 1e-4
    return HT


def _counting_build(monkeypatch):
    """Count real calls to keldyshtk.current.build_selfenergy_aaa -- every
    sharing fix in this module funnels through build_shared_selfenergy,
    which funnels through this one function, so counting it directly
    measures how many independent AAA fits a sweep actually paid for."""
    calls = []
    orig = keldysh_current.build_selfenergy_aaa
    def counting(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)
    monkeypatch.setattr(keldysh_current, "build_selfenergy_aaa", counting)
    return calls


def test_iv_curve_shares_one_interpolant_across_the_voltage_sweep(monkeypatch):
    """iv_curve used to let every voltage in the sweep independently build
    (and discard) its own default AAA fit via dc_current's own
    selfenergy_method="aaa" default -- N voltages, N builds. It should now
    build exactly one, sized to cover the whole array, and every voltage's
    dc_current call should still agree with what an independent per-voltage
    solve gives (small differences are expected: the shared fit is built
    once over a wider window, an independent one is refit per voltage over
    its own narrower window -- both within AAA's own tolerance)."""
    HT = _sc_junction()
    calls = _counting_build(monkeypatch)
    voltages = [0.05, 0.1, 0.15, 0.2]

    Is_shared = HT.get_iv_curve(voltages, **_CHEAP)

    assert len(calls) == 1

    Is_percall = [keldysh_current.dc_current(HT, v, **_CHEAP) for v in voltages]
    assert np.max(np.abs(np.array(Is_shared)-np.array(Is_percall))) < 2e-2


def test_didv_curve_skips_sharing_for_a_normal_junction(monkeypatch):
    """The ordinary (non-superconducting) case must be completely
    unaffected: didv's "auto" method picks the already-cheap "smatrix"
    formula there, so didv_curve must not attempt to build any self-energy
    interpolant, and must still match the equivalent per-energy loop
    (this is also the array-input case that used to hard-fail with a numpy
    broadcasting error before didv_curve existed)."""
    HT = _normal_junction()
    calls = _counting_build(monkeypatch)
    energies = [0.05, 0.1, 0.15]

    Gs_curve = didv_mod.didv_curve(HT, energies, use_aaa=True)

    assert len(calls) == 0
    Gs_loop = [HT.didv(energy=e) for e in energies]
    assert np.allclose(Gs_curve, Gs_loop)
