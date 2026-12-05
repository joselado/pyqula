"""The finite-temperature Keldysh dI/dV is a finite difference of the
current over a bias step dv. At finite temp the default step is clamped
to 0.1*temp; it used to override an explicit dv as well, and the clamped
step amplified the tolerance of the current, so that at temp=1e-3 the
conductance moved by 2e-2 (future_development/bug_audit_10.md, finding 3)."""
import warnings

from pyqula import geometry, heterostructures

cheap = dict(nmax=2, nmax_max=12)


def _junction():
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h1.add_swave(0.3)
    h2 = g.get_hamiltonian(); h2.add_swave(0.3)
    ht = heterostructures.build(h1, h2); ht.delta = 1e-4
    ht.set_coupling(0.33)
    return ht


def test_the_low_temperature_limit():
    """temp/Delta = 3e-3, so the conductance is that of zero temperature"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G0 = _junction().didv(energy=0.9, temp=0., tol=1e-4, **cheap)
        G1 = _junction().didv(energy=0.9, temp=1e-3, tol=1e-4, **cheap)
    assert abs(G1-G0) < 2e-3*abs(G0), (G0, G1)
