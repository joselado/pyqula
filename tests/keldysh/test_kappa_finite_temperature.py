import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk import kappa as kappa_mod


def _sc_junction(delta=0.3, transparency=0.3):
    """Two-lead heterostructure with both leads genuinely superconducting
    -- the case get_kappa_ratio/get_kappa_finite_temperature_energies is
    meant to diagnose (SC vs normal power-law-ratio of the conductance)."""
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h1.add_swave(delta)
    h2 = g.get_hamiltonian(); h2.add_swave(delta)
    HT = heterostructures.build(h1, h2)
    HT.set_coupling(transparency)
    HT.delta = 1e-4
    return HT


def test_get_kappa_finite_temperature_energies_does_not_recurse_or_reference_undefined_helper(monkeypatch):
    """Regression guard for the exact bug this function used to have:
    get_kappa_finite_temperature_energies was defined twice under the same
    name (the second definition shadowed the first and called itself,
    causing infinite recursion) and the first definition referenced an
    undefined get_conductances_finite_temp. Stub out the expensive
    physics (Heterostructure.didv) with an instant fake so this test only
    exercises the plumbing -- SC/normal branch generation, coupling scan,
    thermal-quadrature wiring, self-energy sharing -- not the actual
    Floquet-Keldysh solve, which is what makes a real run of this
    function slow (see _shared_selfenergy_for_branch's docstring)."""
    calls = []
    def fake_didv(self, energy=0.0, **kwargs):
        calls.append(energy)
        return 1.0 + 0.01*abs(energy) # smooth, coupling-independent stand-in
    monkeypatch.setattr(heterostructures.Heterostructure, "didv", fake_didv)

    HT = _sc_junction()
    out = kappa_mod.get_kappa_finite_temperature_energies(
        HT, energies=[0.05, 0.1], temp=0.02)
    assert np.all(np.isfinite(out))
    assert len(out) == 2
    assert len(calls) > 0 # the stub was actually reached, not just imported


def test_get_conductances_finite_temp_matches_direct_thermal_didv_calls():
    """get_conductances_finite_temp must be a thin, correct wrapper: its
    conductances should exactly match calling HT.didv(energy=e,temp=temp)
    directly at the same coupling, for a plain normal-normal junction
    (cheap: routes through "smatrix" + thermaldidv.finite_T_didv, no
    Floquet-Keldysh involved)."""
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h2 = g.get_hamiltonian()
    HT = heterostructures.build(h1, h2)
    HT.delta = 1e-4
    c = 0.4

    energies = [0.1, 0.2]
    temp = 0.05
    ts, Gs = kappa_mod.get_conductances_finite_temp(
        HT=HT, energies=energies, temp=temp, T=c)
    # get_conductances_finite_temp scans two couplings (T*exp(-0.1), T*exp(0.1))
    # around its own reference T -- reproduce the exact same couplings
    # directly through HT.didv(temp=...) and compare there.
    for i, t in enumerate(ts):
        HT.set_coupling(t)
        direct = [HT.didv(energy=e, temp=temp) for e in energies]
        for g_direct, g_wrapped in zip(direct, Gs[i]):
            assert abs(g_direct-g_wrapped) < 1e-8
