"""The pair of a site with itself, Vr(r_i,r_i), is an onsite Hubbard
U = Vr(r_i,r_i) in every route that takes Vr: the mean field
(tests/scf/test_vr_per_pair.py), the Bethe-Salpeter kernel, bare and
screened, and the charge RPA. In a spinless Hamiltonian it is the one-body
term n_i n_i = n_i, on which Hartree and Fock cancel, so it has no effect.

Before, the Bethe-Salpeter kernel dropped it while the mean field kept it
as a U, and the charge RPA took it whole, where U enters the charge
channel at half its value, so Vr(0)=2 acted as U=4 there."""
import numpy as np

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


def test_the_charge_rpa_kernel_of_vr0_is_the_one_of_u():
    h = _gapped().get_multicell()
    _same(_density_v(h, U=2.0), _density_v(h, Vr=_onsite(2.0), rcut=0.5))


def test_the_stored_mean_field_interaction_of_vr0_is_the_one_of_u():
    """The mean field converges to the same state either way (Hartree and
    Fock cancel on the same-spin entry of a site), but the h.V it stores is
    what h.get_bse() screens by default, so Vr(0) must be stored as U is,
    on the up-down entries of the site"""
    h = _gapped()
    kw = dict(filling=0.5, nk=8, mf="ferro", tol=1e-10, verbose=0)
    a = h.get_mean_field_hamiltonian(U=2.0, **kw)
    b = h.get_mean_field_hamiltonian(Vr=_onsite(2.0), rcut=0.5, **kw)
    _same(a.V, b.V)
    ea = a.get_bse(nk=6, screening="rpa").get_energies()[:6].real
    eb = b.get_bse(nk=6, screening="rpa").get_energies()[:6].real
    assert np.max(np.abs(ea - eb)) < 1e-12
