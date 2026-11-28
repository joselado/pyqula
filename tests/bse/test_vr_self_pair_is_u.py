"""The pair of a site with itself, Vr(r_i,r_i), is an onsite Hubbard
U = Vr(r_i,r_i) in every route that takes Vr: the mean field
(tests/scf/test_vr_per_pair.py), the Bethe-Salpeter kernel, bare and
screened, and the charge RPA. In a spinless Hamiltonian it is the one-body
term n_i n_i = n_i, on which Hartree and Fock cancel, so it has no effect.

Before, the Bethe-Salpeter kernel dropped it while the mean field kept it
as a U, and the charge RPA took it whole, where U enters the charge
channel at half its value, so Vr(0)=2 acted as U=4 there."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
from pyqula.chitk.densitychi import _density_v


def _onsite(x):
    """Vr that is x on a site with itself and zero between two sites"""
    return lambda r1, r2: x if np.allclose(r1, r2) else 0.


def _tail(x):
    """A soft Coulomb tail, x/sqrt(r^2+0.25), so Vr(0) = 2x"""
    return lambda r1, r2: x/np.sqrt((r1 - r2).dot(r1 - r2) + 0.25)


def _between_sites(f):
    """The same tail, zero on a site with itself"""
    return lambda r1, r2: 0. if np.allclose(r1, r2) else f(r1, r2)


def _same(a, b):
    assert set(a) == set(b)
    for d in a:
        assert np.max(np.abs(a[d] - b[d])) == 0., d


def _gapped(has_spin=True):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(1.0)
    return h


def test_the_bse_interaction_of_vr0_is_the_one_of_u():
    h = _gapped()
    _same(density_interaction(h, U=2.0),
          density_interaction(h, Vr=_onsite(2.0), rcut=0.5))
    # and with a tail: its value at zero distance adds to U
    f = _tail(0.8)
    _same(density_interaction(h, U=1.0 + 1.6, Vr=_between_sites(f)),
          density_interaction(h, U=1.0, Vr=f))


@pytest.mark.parametrize("kw", [dict(), dict(kernel="direct"),
                                dict(screening="rpa")])
def test_the_exciton_energies_of_vr0_are_the_ones_of_u(kw):
    """The same-spin entries of the site would be seen by the screening
    bubble, so Vr(0) must sit where U sits, on the up-down entries"""
    h = _gapped()
    a = h.get_bse(V=density_interaction(h, U=2.0), nk=6, **kw)
    b = h.get_bse(V=density_interaction(h, Vr=_onsite(2.0), rcut=0.5), nk=6,
                  **kw)
    ea, eb = a.get_energies()[:8].real, b.get_energies()[:8].real
    assert np.max(np.abs(ea - eb)) < 1e-12


def test_the_charge_rpa_kernel_of_vr0_is_the_one_of_u():
    h = _gapped().get_multicell()
    _same(_density_v(h, U=2.0), _density_v(h, Vr=_onsite(2.0), rcut=0.5))


def test_a_spinless_vr0_has_no_effect():
    h = _gapped(has_spin=False)
    f = _tail(0.8)
    _same(density_interaction(h, Vr=f), density_interaction(h,
          Vr=_between_sites(f)))
    hm = h.get_multicell()
    _same(_density_v(hm, Vr=f), _density_v(hm, Vr=_between_sites(f)))


def test_an_infinite_self_pair_raises():
    """A bare 1/r tail needs its zero at zero distance, as in the mean
    field"""
    h = _gapped()
    def coulomb(r1, r2):
        d = np.sqrt((r1 - r2).dot(r1 - r2))
        return np.inf if d < 1e-9 else 1./d
    with pytest.raises(ValueError, match="Vr is not finite"):
        density_interaction(h, Vr=coulomb)
    W = density_interaction(h, Vr=_between_sites(coulomb))
    assert all(np.all(np.isfinite(m)) for m in W.values())


def test_the_stored_mean_field_interaction_of_vr0_is_the_one_of_u():
    """The mean field converges to the same state either way (Hartree and
    Fock cancel on the same-spin entry of a site), but the h.V it stores is
    what h.get_bse() screens by default, so Vr(0) must be stored as U is,
    on the up-down entries of the site"""
    h = _gapped()
    kw = dict(filling=0.5, nk=8, mf="ferro", maxerror=1e-10, verbose=0)
    a = h.get_mean_field_hamiltonian(U=2.0, **kw)
    b = h.get_mean_field_hamiltonian(Vr=_onsite(2.0), rcut=0.5, **kw)
    _same(a.V, b.V)
    ea = a.get_bse(nk=6, screening="rpa").get_energies()[:6].real
    eb = b.get_bse(nk=6, screening="rpa").get_energies()[:6].real
    assert np.max(np.abs(ea - eb)) < 1e-12


@pytest.mark.parametrize("has_spin", [True, False])
def test_the_sparse_and_dense_builders_agree_on_the_self_pair(has_spin):
    from pyqula.scftk.sparsemeanfield import interaction
    from pyqula.scftk.densitydensity import (add_pair_interaction,
                                             take_self_pair)
    from pyqula import specialhopping
    h = _gapped(has_spin=has_spin).get_multicell()
    f = _tail(0.8)
    vs = interaction(h, Vr=f, rcut=2.5)
    v = specialhopping.shell_interaction(h.geometry, [0., 0., 0.],
            h.geometry.neighbor_distances())
    add_pair_interaction(v, h.geometry, f, rcut=2.5)
    vself = take_self_pair(v)
    n = len(h.geometry.r)
    if has_spin:
        v = {d: np.kron(np.array(m), np.ones((2, 2))) for d, m in v.items()}
        for i in range(n):
            v[(0, 0, 0)][2*i, 2*i+1] += vself[i]/2.
            v[(0, 0, 0)][2*i+1, 2*i] += vself[i]/2.
    for d in v:
        dense = vs[d].toarray() if d in vs else 0.*v[d]
        assert np.max(np.abs(dense - v[d])) < 1e-14, d
