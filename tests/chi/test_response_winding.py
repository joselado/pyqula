"""The Chern number of the magnons of a saturated ferromagnet from the
winding of the site-basis spin RPA kernel (chitk/responsewinding.py),
against two routes that do not use the contour: the null vectors of the
Hermitian kernel at the real mode energies, and the TDHF eigenvectors of
bsetk/spinflip.py on the local spin flips. The magnet has an onsite U only,
so the site-basis RPA and the TDHF describe the same modes, and a Zeeman
field, so there is no Goldstone mode."""
import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import geometry
from pyqula.chitk import localspinchi
from pyqula.chitk import responsewinding as rw
from pyqula.topologytk import greenwinding as gw
from pyqula.topologytk.plaquette import chern_from_states

NK = 8
LOWER = [4.0, 4.964] # bands 4.547 to 4.832 and 5.096 to 5.946 at NK=8


@pytest.fixture(scope="module")
def hmf():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(tij=[1.0, 0.3])
    h.add_kane_mele(0.15)
    h.add_zeeman([0., 0., 3.0])
    return h.get_mean_field_hamiltonian(U=8.0, filling=0.5, mf="ferro",
                                        nk=NK, tol=1e-10)


def _direct_chi0(h, q, z, T=1e-3):
    """chi0 of (Sx,Sy,Sz)/2 at a complex z from its Lehmann sum"""
    n = len(h.geometry.r)
    sig = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
           np.array([[1, 0], [0, -1]])]
    ops = []
    for a in range(3):
        for i in range(n):
            m = np.zeros((2*n, 2*n), dtype=np.complex128)
            m[2*i:2*i+2, 2*i:2*i+2] = sig[a]/2.
            ops.append(m)
    hk = h.get_hk_gen()
    ks = h.geometry.get_kmesh(nk=NK)
    out = 0.
    for k in ks:
        e1, u1 = np.linalg.eigh(hk(k))
        e2, u2 = np.linalg.eigh(hk(np.array(k) + q))
        fac = np.subtract.outer(0.5*(1. - np.tanh(e1/(2.*T))),
                                0.5*(1. - np.tanh(e2/(2.*T))))
        X = np.array([np.conj(u1.T)@o@u2 for o in ops])
        out = out + np.einsum("amn,bmn,mn->ab", X, np.conj(X),
                              fac/(np.subtract.outer(e1, e2) - z))
    return out/len(ks)


def test_complex_bubble_is_the_analytic_continuation(hmf):
    q = np.array([0.13, 0.27, 0.])
    x, y = 4.7, 0.3
    # spin_chi at energies=x, delta=y is chi0 in the lower half plane
    _, c = localspinchi.bare_spin_chi(hmf, q=q, energies=[x], nk=NK,
                                      delta=y, T=1e-3)
    assert np.max(np.abs(c[0] - _direct_chi0(hmf, q, x - 1j*y))) < 1e-12
    assert np.max(np.abs(c[0] - _direct_chi0(hmf, q, x + 1j*y))) > 1e-4
    zs = np.array([x + 1j*y, x - 1j*y, 5.1 + 1j*y])
    calls = []
    def counting(h, energies=None, **kwargs):
        calls.append(list(energies))
        return bare(h, energies=energies, **kwargs)
    bare = localspinchi.bare_spin_chi
    localspinchi.bare_spin_chi = counting
    try: out = rw.bare_spin_chi_complex(hmf, q, zs, nk=NK)
    finally: localspinchi.bare_spin_chi = bare
    for (z, m) in zip(zs, out):
        assert np.max(np.abs(m - _direct_chi0(hmf, q, z))) < 1e-12
    # a frequency and its mirror image share one evaluation of the bubble
    assert calls == [[4.7, 5.1]]


def _null_vector(ginv, q, wa, wb):
    """The energy of the mode in [wa, wb] and the null vector of the
    Hermitian kernel there"""
    K = lambda w: ginv(np.array([w + 0j]), q)[0]
    w = brentq(lambda w: np.linalg.det(K(w)).real, wa, wb, xtol=1e-12)
    e, u = np.linalg.eigh(K(w))
    return w, u[:, np.argmin(np.abs(e))]


def _tdhf_amplitude(h, Q):
    """The energy of the lowest TDHF magnon at Q and its amplitude on the
    local spin flip S^+ = Sx + i Sy of every site, <0|A_Q|mode> with
    A_Q = sum_k c^dag_k A^dag c_(k+Q)"""
    from pyqula.bsetk.spinflip import magnon_matrix
    p = magnon_matrix(h, Q=Q, nk=NK)
    assert p.n2 == 0 # saturated: no de-excitation half
    e, X = np.linalg.eigh((p.M + np.conj(p.M.T))/2.)
    el, ho = p.pb.el[p.m1], p.pb.ho[p.m1]
    n = len(h.geometry.r)
    out = []
    for i in range(n):
        A = np.zeros((2*n, 2*n), dtype=np.complex128)
        A[2*i, 2*i+1] = 1. # S^+ of the site i
        me = np.einsum("pa,ab,pb->p", np.conj(el), A, ho)
        out.append(np.sum(X[:, 0]*np.conj(me)))
    return e[0], np.array(out)


@pytest.fixture(scope="module")
def integers(hmf):
    """(c_null, c_tdhf): the plaquette Chern numbers of the lower magnon
    band from two routes that use no contour, the null vectors of the
    response kernel of the raising channel and the TDHF amplitudes on the
    local spin flips. Both are the same at nq=6, 8, 10 and 12, with and
    without a shift of the mesh"""
    ginv, hermitian = rw.spin_kernel(hmf, nk=NK, channel="raising",
                                     kernel="response")
    assert hermitian
    c_null = chern_from_states(
            lambda q: _null_vector(ginv, q, *LOWER)[1][None], nq=6)
    c_tdhf = chern_from_states(lambda q: _tdhf_amplitude(hmf, q)[1][None],
                               nq=6)
    assert abs(round(c_null)) == 1 # not a trivial band
    assert round(c_tdhf) == -round(c_null) # the conjugate bundle
    return round(c_null), round(c_tdhf)


def test_winding_is_the_chern_number_of_the_null_vectors(hmf, integers):
    """The null vector of K at -Q is the conjugate of the TDHF amplitude at
    Q, and the winding of K is the Chern number of the null vectors, so
    minus the winding is the one of the TDHF amplitude"""
    c_null = integers[0]
    ginv, hermitian = rw.spin_kernel(hmf, nk=NK, channel="raising",
                                     kernel="response")
    # a Q of the k-mesh: the bubble at -Q and the TDHF at Q are the same sum
    Q = np.array([1./NK, 2./NK, 0.])
    wk, v = _null_vector(ginv, -Q, *LOWER)
    et, w = _tdhf_amplitude(hmf, Q)
    assert abs(wk - et) < 1e-9 # 1e-14 measured
    assert abs(np.vdot(v, np.conj(w)))/np.linalg.norm(w) > 1. - 1e-8
    assert abs(np.vdot(v, w))/np.linalg.norm(w) < 1. - 1e-3 # not w itself
    # off the mesh the two sample the occupied states on meshes shifted by
    # Q, so they agree only as well as nk is converged (7e-6 measured)
    Q = np.array([0.13, 0.27, 0.])
    wk, v = _null_vector(ginv, -Q, *LOWER)
    et, w = _tdhf_amplitude(hmf, Q)
    assert 1e-9 < abs(wk - et) < 1e-4
    assert abs(np.vdot(v, np.conj(w)))/np.linalg.norm(w) > 1. - 1e-8
    winding = gw.window_chern(ginv, LOWER, nq=8, nz=4, hermitian=True,
                              batched=True)
    assert abs(winding - c_null) < 3e-2 # 2.4e-3 measured, see above


def test_a_bubble_that_is_not_finite_raises(hmf, monkeypatch):
    """On the real axis the bubble is 0/0 at the energy difference of a
    pair of states with equal occupations (seen on a Lieb ferrimagnet at
    Q=0), which bare_spin_chi_complex reports instead of returning it"""
    def broken(h, q=None, energies=None, **kwargs):
        chi = np.zeros((len(energies), 6, 6), dtype=np.complex128)
        chi[-1, 0, 0] = np.nan
        return energies, chi
    monkeypatch.setattr(localspinchi, "bare_spin_chi", broken)
    with pytest.raises(ValueError, match="not finite at z=\\(5.1"):
        rw.bare_spin_chi_complex(hmf, [0., 0., 0.], [4.7, 5.1], nk=NK)


def test_an_exchange_between_neighbors_is_refused():
    """The Fock rung of an interaction between different sites is not in the
    site-basis vertex: without it the lowest magnon of the honeycomb
    ferromagnet with U=8, J1=-1 is at 1.129 instead of 1.116"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    h = h.get_mean_field_hamiltonian(U=8.0, J1=-1.0, filling=0.5, mf="ferro",
                                     nk=4)
    with pytest.raises(NotImplementedError):
        rw.spin_kernel(h)
