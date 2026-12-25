import numpy as np
import pytest

from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

# Spin susceptibility of the local moments of the Kondo lattice mean field,
# the convolution of two f propagators, and its random phase approximation
# with a residual interaction U'(q) (Chen, Stoudenmire, Komijani and
# Coleman, arXiv:2302.09701). The paper writes the Kondo term as
# J'(c^dag sigma c).S, and the loop of this library takes J = 2J'. Every
# test checks an invariant of the construction against an independent
# route, not a recorded number.

DELTA = 0.05
T = 1e-3
JP = 2.0 # the J' of the paper, in units of the hopping


def _chain_kondo(natoms=1):
    g = geometry.chain()
    if natoms > 1: g = g.get_supercell(natoms)
    return KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))


def _converge(h, jp, nk=200):
    n = len(h._kondo_pairs)
    return h.get_mean_field_hamiltonian(J=2*jp, filling=0.5, nk=nk,
            mf=([jp+0j]*n, [0.0]*n), tol=1e-8, maxiter=3000)


@pytest.fixture(scope="module")
def hchain():
    """Converged half-filled chain, the Kondo insulator of the paper"""
    return _converge(_chain_kondo(), JP)


def _bands(k, V):
    """Two bands of the half-filled chain and the weight of the f orbital
    in the upper one"""
    e = 2*np.cos(2*np.pi*k)
    r = np.sqrt((e/2)**2+V**2)
    ep, em = e/2+r, e/2-r
    wp = (ep-e)**2/((ep-e)**2+V**2)
    return em, ep, wp


def _closed_form(V, q, ws, nk):
    """chi^{-+}(q,w) of the appendix of the paper: a hole in the lower
    band and a particle in the upper one, each with its f weight"""
    ks = np.arange(nk)/nk
    em, ep, wp = _bands(ks, V)
    emq, epq, wpq = _bands(ks+q, V)
    z = ws[:, None]-1j*DELTA # this library has the pole at w - i delta
    return np.mean((1-wp)*wpq/(z-(epq-em))-wp*(1-wpq)/(z+(ep-emq)), axis=1)


def _gaps(V):
    e = 2*np.cos(2*np.pi*np.arange(4000)/4000)
    r = np.sqrt((e/2)**2+V**2)
    return 2*V, np.min(e/2+r)-np.max(e/2-r) # direct and indirect gap


@pytest.mark.parametrize("scale", [1.0])
def test_matches_the_two_propagator_formula(hchain, scale):
    V = hchain.hybridization[0].real*scale
    ws = np.linspace(0.0, 8.0, 81)
    nk = 100
    for q in (0.0, 0.17, 0.5):
        e, chi = hchain.get_moment_spinchi(q=[q, 0., 0.], energies=ws, nk=nk,
                delta=DELTA, T=T, hybridization_scale=scale)
        assert chi.shape == (len(ws), 1, 1)
        ref = _closed_form(V, q, ws, nk)
        assert np.max(chi[:, 0, 0].imag) > 0.3 # there is a signal
        assert np.allclose(chi[:, 0, 0], ref, atol=1e-10)


def test_continuum_starts_at_the_direct_and_indirect_gaps(hchain):
    """At q=0 the particle and the hole are at the same k and the
    continuum starts at 2V. At q=pi it starts at the indirect gap, which
    is smaller"""
    V = hchain.hybridization[0].real
    direct, indirect = _gaps(V)
    assert indirect < direct-1.0
    ws = np.linspace(0.0, 8.0, 801)
    kw = dict(energies=ws, nk=400, delta=0.01, T=T)
    for q, gap in [(0.0, direct), (0.5, indirect)]:
        e, chi = hchain.get_moment_spinchi(q=[q, 0., 0.], **kw)
        im = chi[:, 0, 0].imag
        assert np.all(im[ws > 0.05] > 0) # absorption at positive frequency
        onset = ws[np.argmax(im > 0.2*im.max())]
        assert abs(onset-gap) < 0.05
        assert np.max(im[ws < gap-0.3]) < 0.02*im.max()


def test_attractive_residual_interaction_binds_a_magnon(hchain):
    """U' < 0 gives a pole below the continuum, the magnon of the paper
    at strong coupling; U' > 0 pushes the weight up"""
    V = hchain.hybridization[0].real
    indirect = _gaps(V)[1]
    ws = np.linspace(0.0, 6.0, 601)
    kw = dict(q=[0.5, 0., 0.], energies=ws, nk=200, delta=0.02, T=T)
    e, chi0 = hchain.get_moment_spinchi(**kw)
    e, chim = hchain.get_moment_spinchi(U=-2.0, **kw)
    e, chip = hchain.get_moment_spinchi(U=2.0, **kw)
    peak = lambda c: ws[np.argmax(c[:, 0, 0].imag)]
    assert peak(chi0) > indirect-0.05
    assert peak(chim) < indirect-0.1 # a bound state inside the gap
    assert peak(chip) > peak(chi0)
    # the pole is where 1/chi = U', with chi real below the continuum
    ibound = np.argmax(chim[:, 0, 0].imag)
    assert abs(1/chi0[ibound, 0, 0].real+2.0) < 0.05


def test_free_moment_in_a_field_is_excited_by_s_plus():
    """A decoupled moment in a Zeeman field along z has its f electron
    in the spin-down level. S^+ takes it to the spin-up one, so the
    response has one pole at the Zeeman splitting, at positive frequency,
    with weight |<up|S^+|down>|^2 = 1. This goes through the route for a
    spin-split Hamiltonian"""
    b = 0.3
    h = _chain_kondo()
    h.add_zeeman([0., 0., b])
    h2 = h.get_mean_field_hamiltonian(J=0.0, filling=0.5, nk=20,
            tol=1e-7, maxiter=500)
    # the levels of the f site, to know the splitting and its sign
    fup, fdn = h2.intra[2, 2].real, h2.intra[3, 3].real
    assert fup > fdn
    ws = np.linspace(-2.0, 2.0, 801)
    e, chi = h2.get_moment_spinchi(q=[0.1, 0., 0.], energies=ws, nk=8,
            delta=0.01, T=T)
    im = chi[:, 0, 0].imag
    assert abs(ws[np.argmax(np.abs(im))]-(fup-fdn)) < 0.01
    assert abs(np.sum(im)*(ws[1]-ws[0])/np.pi-1.0) < 0.02
    assert np.max(np.abs(im[ws < 0])) < 0.02*np.max(im)


def test_residual_interaction_beyond_the_instability_is_refused():
    """The mean field of a doped chain is unstable to magnetic order with
    momentum q once 2 U' chi^zz(q,0) reaches one, with chi^zz the derivative
    of the moments in a small static field cos(2 pi q j) on the f sites.
    Here it is taken from the levels of a closed ring with the converged
    fields, so the RPA response must exist for U' just below 1/(2 chi^zz)
    and be refused just above it, whatever the broadening delta, which hides
    most of the static response of a metal. In a Zeeman field along z this
    longitudinal channel is the first one to order at q=1/2, although the
    response that is returned is the transverse one"""
    n = 60 # the ring holds the momenta of a mesh of n points
    h0 = _chain_kondo().get_mean_field_hamiltonian(J=1.5, filling=0.15,
            nk=n, mf=(0.3, 0.0), T=0.02, tol=1e-9)
    for zeeman, q in ((0.0, 0.1), (0.1, 0.5)):
        h2 = h0.copy()
        h2.add_zeeman([0., 0., zeeman])
        m = np.asarray(h2.intra)
        x = np.cos(2*np.pi*q*np.arange(n))
        def moment(b): # S_z of the f sites in the field b x
            out = 0.
            for s, sign in ((0, 0.5), (1, -0.5)):
                H = np.zeros((2*n, 2*n), dtype=np.complex128)
                i = np.arange(n)
                H[i, (i+1)%n] = H[(i+1)%n, i] = 1.0
                H[i, i], H[n+i, n+i] = m[s, s], m[2+s, 2+s] + sign*b*x
                H[n+i, i], H[i, n+i] = m[2+s, s], m[s, 2+s]
                e, u = np.linalg.eigh(H)
                f = 1./(np.exp(e/0.02)+1.)
                out = out + sign*((np.abs(u)**2)@f)[n:]
            return out
        b = 1e-4
        dm = (moment(b) - moment(-b))/2.
        chi = 2*np.sum(x*dm)/np.sum(x*x)/b # 2 chi^zz
        assert chi < -2.0
        kw = dict(q=[q, 0., 0.], energies=[0.0], nk=n)
        e, c = h2.get_moment_spinchi(U=0.98/chi, **kw)
        assert np.isfinite(c).all()
        with pytest.raises(ValueError, match="unstable"):
            h2.get_moment_spinchi(U=1.02/chi, **kw)
