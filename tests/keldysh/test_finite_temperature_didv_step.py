"""The finite-temperature Keldysh dI/dV is a finite difference of the
current over a bias step dv. At finite temp the default step is clamped
to 0.1*temp; it used to override an explicit dv as well, and the clamped
step amplified the tolerance of the current, so that at temp=1e-3 the
conductance moved by 2e-2 (future_development/bug_audit_10.md, finding 3)."""
import numpy as np
import warnings

from pyqula import geometry, heterostructures
from pyqula.transporttk import didv as didv_module

cheap = dict(nmax=2, nmax_max=12)


def _junction():
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h1.add_swave(0.3)
    h2 = g.get_hamiltonian(); h2.add_swave(0.3)
    ht = heterostructures.build(h1, h2); ht.delta = 1e-4
    ht.set_coupling(0.33)
    return ht


def test_an_explicit_step_is_kept(monkeypatch):
    seen = []
    def spy(ht, **kwargs):
        seen.append((kwargs["dv"], kwargs.get("tol")))
        return 0.
    monkeypatch.setattr(didv_module, "keldysh_didv", spy)
    ht = _junction()
    ht.didv(energy=0.9, temp=1e-3, dv=1e-3, tol=1e-4)
    ht.didv(energy=0.9, temp=1e-3, tol=1e-4) # the default step, clamped
    assert seen[0] == (1e-3, 1e-4)
    dv, tol = seen[1]
    assert np.isclose(dv, 1e-4) # 0.1*temp
    assert np.isclose(tol, 1e-4*1e-4/0.9e-2) # tightened as the step


def test_the_low_temperature_limit():
    """temp/Delta = 3e-3, so the conductance is that of zero temperature"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G0 = _junction().didv(energy=0.9, temp=0., tol=1e-4, **cheap)
        G1 = _junction().didv(energy=0.9, temp=1e-3, tol=1e-4, **cheap)
    assert abs(G1-G0) < 2e-3*abs(G0), (G0, G1)
