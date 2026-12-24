"""The finite-temperature Keldysh dI/dV is a finite difference of the
current over a bias step dv. At finite temp the default step is clamped
to 0.1*temp; it used to override an explicit dv as well, and the clamped
step amplified the tolerance of the current, so that at temp=1e-3 the
conductance moved by 2e-2 (future_development/bug_audit_10.md, finding 3).
The last test is on the default step at zero temperature."""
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


def test_the_conductance_has_no_unit_of_energy():
    """The dI/dV is the same when every energy is scaled by the same
    factor. The step of the derivative had an absolute floor of 1e-3, ten
    times the gap of the second junction, and gave 1.58 there"""
    G = []
    for s in (1., 1e-3): # unit of energy
        h = geometry.chain().get_hamiltonian(tij=[s])
        h.add_onsite(0.3*s)
        h.add_swave(0.1*s)
        ht = heterostructures.build(h, h.copy())
        ht.set_coupling(0.6)
        G.append(ht.didv(energy=0.2*s, delta=1e-3*s))
    assert abs(G[1]-G[0]) < 1e-6*abs(G[0]), G


def test_the_step_resolves_the_multiple_andreev_structure():
    """At V=2 Delta/n the current has a structure of the width of the
    broadening. The default step, a hundredth of Delta there, was as wide
    as it and gave 0.80; the reference extrapolates two smaller steps with
    a tight tolerance to zero step"""
    D, delta = 0.1, 1e-3
    h = geometry.chain().get_hamiltonian()
    h.add_swave(D)
    ht = heterostructures.build(h, h.copy())
    ht.set_coupling(0.5)
    kw = dict(energy=D/2, delta=delta)
    G = ht.didv(**kw)
    G1, G2 = [ht.didv(dv=dv, tol=1e-5, fixed_nmax=20, **kw)
              for dv in (delta/4, delta/8)]
    assert abs(G - (4*G2-G1)/3) < 1e-2*abs(G), G
