"""The winding number of an inverse Green's function over a window of
frequencies (topologytk/greenwinding.py): against h.get_chern() and the
plaquette sum of topologytk/plaquette.py, with the two things the
two-derivative integrand of topologytk/green.py cannot do, a constant
non-unitary rescaling of G^-1 and a frequency-dependent self-energy, and
the contribution of a zero of G."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.topologytk import greenwinding as gw
from pyqula.topologytk.plaquette import chern_from_states

I2 = np.identity(2)


def _haldane(t2):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_onsite(0.05) # a small shift, so zero is not a symmetry point
    return h


def _band_edges(f, h, nk=24):
    """(min, max) of every band of the matrix function f over a k-mesh"""
    es = np.array([np.linalg.eigvalsh(f(k)) for k in h.geometry.get_kmesh(nk=nk)])
    return np.array([es.min(axis=0), es.max(axis=0)]).T


@pytest.mark.parametrize("t2", [0.2])
def test_lower_band_matches_get_chern(t2):
    h = _haldane(t2)
    hk = h.get_hk_gen()
    c0 = round(h.get_chern(nk=20, write=False))
    assert abs(c0) == 1 # a Chern insulator, so the sign is tested
    e = _band_edges(hk, h)
    window = [e[0, 0] - 0.5, (e[0, 1] + e[1, 0])/2.] # the lower band
    ginv = lambda z, q: z*I2 - hk(q)
    err = [abs(gw.window_chern(ginv, window, nq=nq, nz=10) - c0)
           for nq in (6, 12)]
    assert err[1] < 1e-4 # 4.6e-6 measured at nq=12
    assert err[1] < err[0]/10. # 1.9e-3 at nq=6: not quantized on a mesh
    # the central difference converges as 1/nq^2
    errc = [abs(gw.window_chern(ginv, window, nq=nq, nz=10,
                                derivative="central") - c0) for nq in (8, 16)]
    assert errc[1] < 0.1
    assert 3. < errc[0]/errc[1] < 5.
    # both bands
    both = [e[0, 0] - 0.5, e[1, 1] + 0.5]
    assert abs(gw.window_chern(ginv, both, nq=8, nz=10)) < 1e-8


def _bath():
    """A Haldane model with one flat bath level e_b per site, coupled by V,
    as the enlarged Hamiltonian and as the self-energy V^2/(z - e_b)"""
    h = _haldane(0.2)
    hk = h.get_hk_gen()
    eb, V = 0.1, 0.6
    hbig = lambda q: np.block([[hk(q), V*I2], [V*I2, eb*I2]])
    ginv = lambda z, q: z*I2 - hk(q) - V**2/(z - eb)*I2
    return h, hk, hbig, ginv, eb


def test_self_energy_window_gives_the_bands_of_the_enlarged_hamiltonian():
    h, hk, hbig, ginv, eb = _bath()
    cs = [chern_from_states(lambda q, b=b: np.linalg.eigh(hbig(q))[1].T[b:b+1],
                            nq=12) for b in range(4)]
    assert np.allclose(np.round(cs), [1, -1, 1, -1]) # not a trivial case
    e = _band_edges(hbig, h)
    ends = [e[0, 0] - 0.5] + [(e[i, 1] + e[i+1, 0])/2. for i in range(3)]
    for (a, b, has_eb) in [(0, 1, False), (1, 2, False), (2, 3, True),
                           (1, 3, True)]:
        window = [ends[a], ends[b]]
        assert (window[0] < eb < window[1]) == has_eb
        c = gw.window_chern(ginv, window, nq=12, nz=12)
        # the zero of G at e_b has the identity as residue, a trivial
        # bundle, so it adds nothing; 1.7e-5 at most measured
        assert abs(c - round(sum(cs[a:b]))) < 1e-3


def test_count_of_poles_minus_zeros_in_the_window():
    """full_output=True returns the count of poles of G minus its zeros at
    each q, from Tr[G d_z G^-1]. The lower Haldane band: 1 at every q. A
    window that holds only the zero of G at e_b of Sigma = Delta^2 P/(z - e_b):
    -1, where the trace of G gives 3e-11. Measured 4e-10 and 5.9e-7 from
    the integers at nz=12."""
    h = _haldane(0.2)
    hk = h.get_hk_gen()
    ginv = lambda z, q: z*I2 - hk(q)
    r = gw.window_chern(ginv, [-3.5, 0.], nq=6, nz=12, full_output=True)
    assert r.count.shape == (6, 6) and r.qs.shape == (6, 6, 3)
    assert np.max(np.abs(r.count - 1.)) < 1e-8
    assert abs(r.chern - gw.window_chern(ginv, [-3.5, 0.], nq=6, nz=12)) < 1e-14
    assert np.allclose(r.chern, np.mean(r.density))
    eb, delta = 0.1, 1.0
    def plow(q):
        e, u = np.linalg.eigh(hk(q))
        return np.outer(u[:, 0], np.conj(u[:, 0]))
    ginv2 = lambda z, q: z*I2 - hk(q) - delta**2*plow(q)/(z - eb)
    e1 = _band_edges(hk, h)[0]
    em = (e1 + eb)/2. - np.sqrt(((e1 - eb)/2.)**2 + delta**2)
    window = [np.max(em) + 0.3, eb + 0.12]
    for hermitian in (True, False):
        r = gw.window_chern(ginv2, window, nq=6, nz=12, hermitian=hermitian,
                            full_output=True)
        assert np.max(np.abs(r.count + 1.)) < 1e-5
