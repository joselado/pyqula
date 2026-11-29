"""The jax path of kappa (transporttk.kappa_jax) must compute what the
secant path computes for the same keywords, or leave the call to it.

It used to receive only `energy` and `T`, so `delta=`, `component=`,
`method=` and `temp=` (which reaches get_kappa_ratio through
DualLocalProbe and Embedding.get_kappa) were dropped in silence
(future_development/bug_audit_10.md, finding 2)."""
import numpy as np
import pytest

pytest.importorskip("jax")

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa as kmod
from pyqula.transporttk import kappa_jax
from pyqula.embeddingtk.kappa import DualLocalProbe

E = 0.05


def _sample():
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.1)
    return h


def test_delta_of_the_call_is_the_delta_of_the_probe():
    lp = LocalProbe(_sample(), delta=1e-3, T=0.2)
    for delta in [1e-2, 1e-5]:
        k_call = lp.get_kappa(energy=E, delta=delta)
        k_probe = LocalProbe(_sample(), delta=delta, T=0.2).get_kappa(energy=E)
        assert np.isclose(k_call, k_probe, rtol=1e-10), (delta, k_call, k_probe)
    # and the broadening does change kappa here, so the check means something
    assert abs(lp.get_kappa(energy=E, delta=1e-2)-lp.get_kappa(energy=E)) > 0.1


def test_delta_agrees_with_the_secant(monkeypatch):
    """The secant estimates the same derivative, to its own bias"""
    lp = LocalProbe(_sample(), delta=1e-3, T=0.2)
    k_jax = lp.get_kappa(energy=E, delta=1e-2)
    monkeypatch.setattr(kappa_jax, "get_kappa_ratio_jax", lambda *a, **k: None)
    k_secant = lp.get_kappa(energy=E, delta=1e-2)
    assert k_jax != k_secant # two code paths
    assert abs(k_secant-k_jax) < 1e-2, (k_secant, k_jax)


def test_the_andreev_component_is_not_the_full_kappa():
    """component="hole" has no power law on the normal branch, which has no
    Andreev reflection: it raises instead of returning the full kappa"""
    lp = LocalProbe(_sample(), delta=1e-3, T=0.2)
    with pytest.raises(ValueError):
        lp.get_kappa(energy=E, component="hole")


def test_temp_reaches_the_finite_temperature_kappa(monkeypatch):
    """DualLocalProbe (and so Embedding.get_kappa) passes temp straight to
    get_kappa_ratio, which now dispatches it as LocalProbe.get_kappa does"""
    calls = []
    def finite_T(HT, energies=None, temp=None, **kwargs):
        calls.append((type(HT).__name__, list(energies), temp))
        return np.array([7.0]*len(energies))
    monkeypatch.setattr(kmod, "get_kappa_finite_temperature_energies", finite_T)
    lp = LocalProbe(_sample(), delta=1e-3, T=0.2)
    assert DualLocalProbe(lp).get_kappa(energy=E, T=0.2, temp=0.05) == 7.0
    assert lp.get_kappa(energy=E, temp=0.05) == 7.0
    assert calls == [("DualLocalProbe", [E], 0.05), ("LocalProbe", [E], 0.05)]
