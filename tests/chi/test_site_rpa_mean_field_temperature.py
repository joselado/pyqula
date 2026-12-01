"""The site-basis RPA of an onsite Hubbard U reads the temperature of the
mean-field loop, as the pair basis does (decided on 28 November 2026).

The Goldstone zero of the transverse kernel 1 - U chi0 at q=0, w=0 is
exact only when chi0 has the occupations the loop was converged with. For
an onsite U the spin-flip pairs at q=0 are split by the exchange U m, so
U chi0 = m(T)/m: the moment of the bubble's occupations over the moment
of the loop. In a metal whose loop, at T=1e-7, leaves a degenerate shell
of the mesh partly filled at the Fermi level, any bubble temperature above
1e-7 fills that shell differently, and the residual stays at
|1 - m(T)/m| for every delta. At the temperature of the loop it is
delta/(U m), strictly proportional to delta. So T=None is h.temperature on
these routes; the bare response (RPA=False) keeps T=delta, and so does a
Hamiltonian that does not come from a loop.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk.rpa import rpa_kernel_ops
from pyqula.chitk.spinchi import (_full_spin_operators, _full_spin_U,
                                  _site_route_kwargs, _use_pair_basis)

NK = 30
U = 8.0
FILLING = 0.2 # 0.4 electrons per site


@pytest.fixture(scope="module")
def metal():
    """A partly polarized ferromagnetic Hubbard metal on the square lattice,
    U only, converged at the default T=1e-7"""
    h = geometry.square_lattice().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 0.5])
    hm = h.get_mean_field_hamiltonian(U=U, filling=FILLING, mf=mf, nk=NK,
                                      tol=1e-10, maxiter=3000, mix=0.3)
    m = abs(hm.get_vev("sz", nk=NK)[0])
    assert not _use_pair_basis(hm) # the site basis
    assert abs(hm.get_gap()) < 1e-6 # a metal
    assert 0.01 < m < 2*FILLING - 0.01 # partly polarized
    return hm, m


def _residual(h, delta, T):
    """smallest |eigenvalue| of 1 - U chi0 at q=0 and w=0"""
    _, ks = rpa_kernel_ops(h, ops=_full_spin_operators(h), V=_full_spin_U(h),
            q=[0., 0., 0.], energies=np.array([0.]), delta=delta, nk=NK, T=T)
    return np.min(np.abs(np.linalg.eigvals(ks[0])))


def test_the_goldstone_zero_needs_the_temperature_of_the_loop(metal):
    hm, m = metal
    for delta in (1e-3, 1e-4):
        # at the loop's T: the broadening alone, delta/(U m)
        r = _residual(hm, delta, hm.temperature)
        assert abs(r*U*m/delta - 1.) < 1e-3
        # at T=delta: the change of the moment, for every delta. A direct
        # call of the kernel with T given has the Fermi level at zero, so
        # its moment is the one of a copy of hm that does not carry the
        # filling of the loop; hm itself holds the charge of the loop at
        # T=delta, and its moment there is m to 3e-7
        hz = hm.copy(); hz.filling = None
        mT = abs(hz.get_vev("sz", nk=NK, T=delta)[0])
        assert abs(_residual(hm, delta, delta) - abs(1. - mT/m)) < 1e-3
        assert _residual(hm, delta, delta) > 10*r


def test_the_magnon_is_gapless_at_the_default(metal):
    """The lowest pole of get_magnon_bands at q=0 goes to zero with delta
    at T=None. At T=delta given by hand it used to keep a gap, since the
    Fermi-Dirac weight at zero energy filled the shell of the loop with
    another charge and another moment. The response now takes the
    occupations of the loop at that T, the shell filled with the charge of
    the loop, so the magnon stays gapless (measured 3.3e-8 at delta=1e-4,
    the same as at T=None); a copy of hm without the filling of the loop
    keeps the old gap"""
    hm, m = metal
    es = np.linspace(0., 0.05, 51)
    def lowest(delta, **kw):
        _, ws, _ = hm.get_magnon_bands(qpath=[[0., 0., 0.]], nk=NK,
                                       energies=es, delta=delta, **kw)
        return np.min(ws)
    w3, w4 = lowest(1e-3), lowest(1e-4)
    assert w3 < 1e-4 and w4 < w3/50.
    assert lowest(1e-4, T=1e-4) < w3/50. # the charge of the loop
    hz = hm.copy(); hz.filling = None # the occupations at zero energy
    _, ws, _ = hz.get_magnon_bands(qpath=[[0., 0., 0.]], nk=NK, energies=es,
                                   delta=1e-4, T=1e-4)
    assert np.min(ws) > 100*w4 # T=delta at zero energy gaps it


def test_t_none_is_the_temperature_of_the_loop(metal):
    hm, _ = metal
    kw = dict(q=[0.1, 0., 0.], energies=np.array([0., 0.2]), delta=1e-2,
              nk=NK)
    for f in (hm.get_spinchi_full, hm.get_spinchi_ladder):
        a = np.array(f(**kw)[1])
        assert np.array_equal(a, np.array(f(T=hm.temperature, **kw)[1]))
        assert not np.allclose(a, np.array(f(T=1e-2, **kw)[1]), atol=1e-6)
    es = np.linspace(0., 1., 41)
    a = hm.get_magnon_bands(qpath=[[0.1, 0., 0.]], nk=NK, energies=es,
                            delta=1e-2)
    b = hm.get_magnon_bands(qpath=[[0.1, 0., 0.]], nk=NK, energies=es,
                            delta=1e-2, T=hm.temperature)
    for x, y in zip(a, b): assert np.array_equal(x, y)


def test_the_bare_response_keeps_t_delta(metal):
    hm, _ = metal
    kw = dict(q=[0., 0., 0.], energies=np.array([0., 0.2]), delta=1e-2,
              nk=NK, RPA=False)
    for f in (hm.get_spinchi_full, hm.get_spinchi_ladder):
        assert np.array_equal(np.array(f(**kw)[1]),
                              np.array(f(T=1e-2, **kw)[1]))


def test_without_a_loop_the_default_is_t_delta(metal):
    hm, _ = metal
    h = hm.copy()
    h.temperature = 0. # as a Hamiltonian that does not come from a loop
    kw = dict(q=[0.1, 0., 0.], energies=np.array([0., 0.2]), delta=1e-2,
              nk=NK)
    for f in (h.get_spinchi_full, h.get_spinchi_ladder):
        assert np.array_equal(np.array(f(**kw)[1]),
                              np.array(f(T=1e-2, **kw)[1]))
    # the bond-only spinon saddle, whose loop has no magnetic channel
    s = hm.copy()
    s.site_spin_vertex = True
    assert _site_route_kwargs(s, {"delta": 1e-2}) == {"delta": 1e-2}
    assert _site_route_kwargs(hm, {"delta": 1e-2})["T"] == hm.temperature


def test_an_insulator_does_not_care():
    """The control: a saturated ferromagnetic chain at half filling has a
    gap, the bubble temperature changes no occupation, and the residual is
    delta/(U m) at either temperature"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 3.0])
    hm = h.get_mean_field_hamiltonian(U=10.0, filling=0.5, mf=mf, nk=60,
                                      tol=1e-10)
    assert hm.get_gap() > 1.
    for delta in (1e-2, 1e-3):
        _, ka = rpa_kernel_ops(hm, ops=_full_spin_operators(hm),
                V=_full_spin_U(hm), q=[0., 0., 0.], energies=np.array([0.]),
                delta=delta, nk=60, T=delta)
        _, kb = rpa_kernel_ops(hm, ops=_full_spin_operators(hm),
                V=_full_spin_U(hm), q=[0., 0., 0.], energies=np.array([0.]),
                delta=delta, nk=60, T=hm.temperature)
        ra = np.min(np.abs(np.linalg.eigvals(ka[0])))
        rb = np.min(np.abs(np.linalg.eigvals(kb[0])))
        assert abs(ra - rb) < 1e-12 and abs(rb*10./delta - 1.) < 1e-6
