"""A ribbon and a film turn the crystal, and the spins turn with it."""
import numpy as np
import pytest

from pyqula import algebra, films, geometry, ribbon


def _levels(h, k):
    return np.linalg.eigvalsh(algebra.todense(h.get_hk_gen()(k)))


def test_a_field_along_a_spin_orbit_ribbon_keeps_the_mirror():
    """In a Rashba ribbon the mirror across its axis flips the spin along it
    and keeps the momentum. So <sx>=0 in every band, and together with time
    reversal it gives E(k)=E(-k) in a field along the ribbon. a1 of the
    honeycomb lattice is at 30 degrees from x, the axis of the ribbon. The
    field put in the bulk along a1, before the cut, gives the same levels"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.4)
    h.add_swave(0.2)
    hr = ribbon.bulk2ribbon(h, n=4)
    hr.add_exchange([0.3, 0., 0.])
    e = _levels(hr, [0.13, 0., 0.])
    assert np.allclose(e, _levels(hr, [-0.13, 0., 0.]), atol=1e-8)
    a1 = h.geometry.a1
    h.add_exchange(0.3*a1/np.linalg.norm(a1))
    e1 = _levels(ribbon.bulk2ribbon(h, n=4), [0.13, 0., 0.])
    assert np.allclose(e, e1, atol=1e-8)


@pytest.mark.parametrize("film", [films.build, films.hamiltonian_film])
def test_a_field_normal_to_a_film_before_or_after_the_cut(film):
    """A field along the normal of a1 and a2 in the bulk of a pyrochlore
    lattice with spin-orbit coupling is a field along z in its film"""
    g = geometry.pyrochlore_lattice()
    h = g.get_hamiltonian()
    h.add_kane_mele(0.2)
    normal = np.cross(g.a1, g.a2)
    hb = h.copy()
    hb.add_exchange(0.3*normal/np.linalg.norm(normal))
    hf = film(h, nz=2)
    hf.add_exchange([0., 0., 0.3])
    k = [0.13, 0.27, 0.]
    assert np.allclose(_levels(film(hb, nz=2), k), _levels(hf, k), atol=1e-8)
