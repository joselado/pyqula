"""broadening="mermin" of the bare response, chiAB_q.

The Lorentzian broadening puts omega - i*delta in every Lindhard
denominator, so its static limit depends on delta, and a mesh through the
nesting points mixes it with the delta -> 0 weight f' of the degenerate
pairs: on the half-filled chain at q=pi, T=delta=0.1, nk=200 gave a static
value 4% off the one of odd nk. Mermin's conserving form (Phys. Rev. B 1,
2362 (1970)), on the sites of the lattice, relaxes toward the local
equilibrium with the same site densities:

  chi_M(w) = z chi_s [w chi_s + (z - w) chi(z)]^-1 chi(z),  z = w - i delta

Its invariants: chi_M(0) is the exact static response at any delta and nk;
the response of the total charge vanishes at q=0 and w != 0; and it is the
Lorentzian response once delta is small."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk.chiAB import chiAB_q


def _chain():
    return geometry.chain().get_hamiltonian(has_spin=False)


def _chi(h, **kw):
    e, c = h.get_chi(**kw)
    return np.array(c)


def test_the_static_value_is_the_exact_one_at_any_delta_and_mesh():
    """The reference is the triangle integration at delta=0, an independent
    code path that integrates the Fermi steps exactly inside the mesh"""
    h = _chain()
    ref = _chi(h, q=[0.5, 0, 0], nk=400, energies=[0.], delta=0., T=0.1,
               integration="triangle")[0]
    for delta in (0.1, 0.02):
        for nk in (200, 201):
            c = _chi(h, q=[0.5, 0, 0], nk=nk, energies=[0.], delta=delta,
                     T=0.1, broadening="mermin")[0]
            assert abs(c - ref) < 1e-3*abs(ref), (delta, nk)
    # while the Lorentzian static value moves with delta and with the parity
    lor = [_chi(h, q=[0.5, 0, 0], nk=nk, energies=[0.], delta=0.1,
                T=0.1)[0] for nk in (200, 201)]
    assert abs(lor[0] - lor[1]) > 0.02*abs(ref)


def test_the_total_charge_does_not_respond_at_zero_momentum():
    """At q=0 the total charge commutes with h, so its response vanishes
    at any w != 0. On a two-site cell with a doped band"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(0.5)
    ws = np.array([0.05, 0.3, 1.0])
    e, m = chiAB_q(h, q=[0., 0., 0.], nk=12, energies=ws, delta=0.1, T=0.05,
                   mode="matrix", broadening="mermin")
    for x in m:
        assert abs(np.sum(x)) < 1e-10*np.max(np.abs(x))
    e, m = chiAB_q(h, q=[0., 0., 0.], nk=12, energies=ws, delta=0.1, T=0.05,
                   mode="matrix")
    assert abs(np.sum(m[0])) > 1e-3 # the Lorentzian one does respond


def test_a_spin_density_takes_mermin_and_a_mixed_one_raises():
    """Sz is conserved without spin-orbit coupling, and its response is
    then the charge one of each spin. With Rashba coupling it is not"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.4)
    kw = dict(q=[0.2, 0, 0], nk=40, energies=[0., 0.3], delta=0.1, T=0.1,
              broadening="mermin")
    c = _chi(h, A="sz", B="sz", **kw)
    assert np.all(np.isfinite(c))
    h.add_rashba(0.3)
    with pytest.raises(ValueError, match="conserves"):
        _chi(h, A="sz", B="sz", **kw)
    with pytest.raises(ValueError, match="A = B"):
        _chi(h, A="sz", B=None, **kw)
