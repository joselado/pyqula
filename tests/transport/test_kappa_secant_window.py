"""The secant of kappa, d log G / d log t from two couplings, is centred
in log t, so its error is of second order. The window [0.9T,1.1T] was not
centred, and its first-order error reached 2e-2 on kappa
(future_development/bug_audit_10.md, finding 8)."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa as kmod


def _swave(D):
    h = geometry.chain().get_hamiltonian()
    h.add_swave(D)
    return h


def test_the_window_is_centred_and_keeps_its_width():
    ts = kmod.secant_couplings(0.3)
    assert np.isclose(np.mean(np.log(ts)), np.log(0.3))
    assert np.isclose(np.log(ts[1]/ts[0]), 0.2)


def _slope(ht, c, eps):
    """d log G / d log t by a centred difference of half width eps"""
    g = []
    for t in [c*np.exp(-eps), c*np.exp(eps)]:
        ht.set_coupling(t)
        g.append(ht.didv(energy=0.))
    return np.log(g[1]/g[0])/(2*eps)


def test_the_secant_agrees_with_richardson():
    """N-S junction at c=0.4, where the old window was 5.2e-3 off"""
    ht = heterostructures.build(_swave(0.), _swave(0.01)); ht.delta = 1e-7
    c = 0.4
    def richardson(ht):
        return (4*_slope(ht, c, 0.01)-_slope(ht, c, 0.02))/3
    exact = (richardson(kmod.generate_HT(ht, SC=True))
             / richardson(kmod.generate_HT(ht, SC=False)))
    assert abs(ht.get_kappa(energy=0., T=c)-exact) < 2.5e-3


def test_the_secant_agrees_with_the_jax_derivative(monkeypatch):
    pytest.importorskip("jax")
    from pyqula.transporttk import kappa_jax
    lp = LocalProbe(_swave(0.01), delta=1e-7, T=0.6)
    exact = lp.get_kappa(energy=0.)
    monkeypatch.setattr(kappa_jax, "get_kappa_ratio_jax", lambda *a, **k: None)
    secant = lp.get_kappa(energy=0.)
    assert exact != secant # two code paths
    assert abs(secant-exact) < 1e-3, (secant, exact) # was 6.2e-3
