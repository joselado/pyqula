"""The Chebyshev (KPM) response chi_AB(q,w) of chitk/kpmchi.py against the
Lehmann sum of chitk/chiAB.py.

The expansion uses two Hamiltonians, H(k) and H(k+q), so the checks are at
a finite q with complex hoppings (the Haldane term), where a wrong gauge or
a swapped pair of Hamiltonians shows. The line shape of a KPM kernel is
not a Lorentzian, so the spectrum is compared through quantities that do
not depend on it: the moments, the spectral weight in frequency windows
and the static response.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import kpmchi
from pyqula.chitk import chiAB

Q = np.array([0.25,0.1,0.])
T = 0.1


def _cell():
    """Gapped honeycomb with a Haldane term and onsite disorder in a 2x2
    supercell, 8 orbitals, and a random Hermitian cell operator"""
    rng = np.random.default_rng(2)
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    h.add_haldane(0.1)
    h.intra = h.intra + np.diag(0.4*(rng.random(len(g.r))-0.5))
    n = h.intra.shape[0]
    A = np.diag(rng.random(n)) + 0j
    A[0,1],A[1,0] = 0.3j,-0.3j
    return h,A


def _pairs(h,A,st):
    """Every Lehmann term: (f_i - f_j) A_ij B_ji/N_k and E_i - E_j"""
    hk = h.get_hk_gen()
    f = lambda e: 1./(1.+np.exp(e/T))
    Fs,Ds = [],[]
    for k,kq in zip(st.ks,st.kqs):
        e1,U1 = np.linalg.eigh(hk(k))
        e2,U2 = np.linalg.eigh(hk(kq))
        Aij = U1.conj().T@A@U2
        Bji = U2.conj().T@A@U1
        Fs.append(((f(e1)[:,None]-f(e2)[None,:])*Aij*Bji.T).ravel())
        Ds.append((e1[:,None]-e2[None,:]).ravel())
    return np.concatenate(Fs)/len(st.ks),np.concatenate(Ds)


def test_chebyshev_pair_moments_match_the_diagonalization():
    """Tr[A T_n(H(k+q)) B T_m(H(k))] from the recursion equals the one from
    the eigenstates of the two Hamiltonians"""
    h,A = _cell()
    st = kpmchi._PairSetup(h,A,A,Q,nk=3,npol=60)
    mu = next(kpmchi.pair_moments(st,trace="exact"))[0,0]
    ref = kpmchi.exact_pair_moments(st)
    assert np.max(np.abs(mu-ref)) < 1e-12*np.max(np.abs(ref))


def test_spectral_weight_in_frequency_windows_is_the_lehmann_sum():
    """The integral of S(w) over a window of frequencies is the sum of
    (f_i - f_j) A_ij B_ji over the transitions inside it, whatever the line
    shape, up to the part of a line that leaks across the window edge"""
    h,A = _cell()
    st = kpmchi._PairSetup(h,A,A,Q,nk=3,npol=250)
    F,D = _pairs(h,A,st)
    mu = next(kpmchi.pair_moments(st,trace="exact"))
    grid = np.linspace(-7.,7.,1401)
    S = kpmchi.spectral_function(st,mu,grid,T=T)
    total = np.sum(np.abs(F))
    for lo,hi in [(-7.,-2.),(-2.,-0.5),(0.5,2.),(2.,7.)]:
        m = (grid>lo)&(grid<hi)
        ex = np.sum(F[(D>lo)&(D<hi)])
        assert abs(ex) > 0.05*total # a real signal in the window
        assert abs(np.trapezoid(S[m],grid[m])-ex) < 0.01*total


def test_static_response_matches_chiab():
    """Re chi(q,0) is the principal value integral of S(w)/w, which does
    not depend on the line shape when the lines are narrow, and equals the
    Lehmann sum of chiAB at a small delta"""
    h,A = _cell()
    e,c = h.get_kpm_chi(energies=[0.],A=A,B=A,q=Q,nk=3,npol=200,T=T,
            trace="exact")
    e,r = chiAB.chiAB_q(h,energies=[0.],q=Q,nk=3,delta=1e-3,T=T,
            mode="matrix",pAs=np.array([A]),pBs=np.array([A]))
    r = np.array(r).ravel()
    assert abs(r[0].real) > 0.1
    assert abs(c[0].real-r[0].real) < 2e-3*abs(r[0].real)


def test_random_vectors_agree_with_the_exact_trace():
    """The stochastic estimate is within a few error bars of the exact
    trace, and the error bar is not zero"""
    h,A = _cell()
    ws = np.array([-2.,-1.,1.,2.])
    kw = dict(energies=ws,A=A,B=A,q=Q,nk=2,npol=60,T=T)
    e,c0 = h.get_kpm_chi(trace="exact",**kw)
    e,c1,err = h.get_kpm_chi(ntries=8,seed=3,return_error=True,**kw)
    e,c2 = h.get_kpm_chi(ntries=8,seed=3,**kw)
    assert np.allclose(c2,c1,atol=1e-12*np.max(np.abs(c1))) # mean first
    assert np.all(err > 0.)
    assert np.all(np.abs(c1-c0) < 5.*err)


def test_kpm_chi_refuses_what_it_does_not_do():
    h,A = _cell()
    with pytest.raises(ValueError,match="stochastic"):
        h.get_kpm_chi(energies=[0.],A=A,B=A,trace="nope")
    with pytest.raises(ValueError,match="spinful"):
        h.get_kpm_chi(energies=[0.],A="sz",B="sz")
    with pytest.raises(ValueError,match="shape"):
        h.get_kpm_chi(energies=[0.],A=np.eye(3),B=np.eye(3))
    hn = geometry.chain().get_hamiltonian(has_spin=True)
    hn.setup_nambu_spinor()
    with pytest.raises(NotImplementedError,match="Nambu"):
        hn.get_kpm_chi(energies=[0.])
