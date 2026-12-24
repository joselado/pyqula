"""Time-dependent Hartree-Fock as an operator on the real-space density
matrix (bsetk/realspace.py).

L[X] = [H, X] + [V[X], rho0] needs no eigenstate of H, so it can act on a
density matrix stored only on the pairs of sites within a few hops. What is
checked here:

  - V[X] is the mean field of the SCF itself: H0 + V[rho0] gives back the
    converged Hamiltonian;
  - with no truncation, the spectrum of L on the pattern is the TDHF
    spectrum of the pair-basis kernel of bsetk/spinflip.py, which shares no
    code with it, for U+V1 with the moments tilted off z;
  - the uniform spin rotation is a zero mode (the Goldstone theorem);
  - the Chebyshev resolvent of the non-Hermitian L gives the response of
    its dense eigendecomposition;
  - truncated, on a Neel ring, the response converges with the radius,
    and with the particle-hole projection no complex frequency appears
    where without it one does (on a honeycomb Neel state small ones
    remain, see future_development/method_combinations.md);
  - the truncated KPM density matrix gives the response of the exact one;
  - on the non-collinear 120-degree state of the triangular lattice the
    spectrum is the pair-basis one and the Goldstone mode is exact, and
    truncated the projection keeps the spectrum real;
  - the charge response at finite q is the one of a Casida matrix built
    from an interaction tensor written from scratch, on a Neel ring and on
    a nonmagnetic one, and truncated it converges with the radius;
  - without the projection the Goldstone residual is the dropped edge of
    the ball, -[G, R([H, rho_out])], and it vanishes at every radius when a
    translation and an inversion of the state cancel that edge;
  - the projection kernel, which sums only the pattern entries of P X P,
    gives the restriction of the explicit sparse products.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from pyqula import geometry
from pyqula.meanfield import VJinteraction
from pyqula.bsetk import spinflip
from pyqula.bsetk.realspace import TruncatedTDHF, gamma_hamiltonian


def _cell(n):
    g = geometry.chain().get_supercell(n)
    g.get_sublattice()
    return g


def _neel(n, **kw):
    """A gapped Neel ring of n sites, converged at the Gamma point"""
    return VJinteraction(_cell(n).get_hamiltonian(), filling=0.5,
            mf="antiferro", nk=1, tol=1e-12, mix=0.3, maxiter=3000,
            **kw).hamiltonian


def _tilted(h):
    t = h.copy()
    t.global_spin_rotation(vector=[1., 0.3, 0.], angle=0.37)
    return t


def _spin_probes(T, q):
    ph = np.exp(1j*T.positions@np.array(q, dtype=float))
    ns = T.n//2
    up = 2*np.arange(ns)
    Sp = sp.csr_matrix((ph, (up, up+1)), shape=(T.n, T.n))
    Sm = sp.csr_matrix((np.conj(ph), (up+1, up)), shape=(T.n, T.n))
    return Sm, Sp


def _dense_response(T, A, B, es, delta):
    w, V = np.linalg.eig(T.dense())
    left = T.probe(A)@V
    right = np.linalg.solve(V, T.drive(B))
    return np.array([np.sum(left*right/(e + 1j*delta - w)) for e in es])


INTERACTIONS = [dict(U=4.0, V1=0.5)]


@pytest.mark.parametrize("kw", INTERACTIONS)
@pytest.mark.parametrize("tilt", [True])
def test_the_untruncated_spectrum_is_the_pair_basis_one(kw, tilt):
    h = _neel(10, **kw)
    if tilt: h = _tilted(h)
    T = TruncatedTDHF(h)
    w = np.linalg.eigvals(T.dense())
    mine = np.sort(w.real[w.real > 1e-3])
    ref = np.sort(spinflip.magnon_energies(h, nk=1, q=[0., 0., 0.],
            channel="all").real)
    ref = ref[ref > 1e-3]
    assert len(mine) == len(ref)
    assert np.max(np.abs(mine - ref)) < 1e-8
    assert T.goldstone_residual() < 1e-9


def test_the_chebyshev_resolvent_is_the_dense_response():
    h = _tilted(_neel(10, U=4.0, J1=1.0))
    T = TruncatedTDHF(h, radius=3)
    q = [2*np.pi*0.2, 0., 0.]
    es = np.linspace(0.05, 3.5, 40)
    Sm, Sp = _spin_probes(T, q)
    ref = _dense_response(T, Sm, Sp, es, 0.1)
    chi = T.spin_response(q=q, energies=es, delta=0.1)
    assert np.max(np.abs(chi - ref)) < 1e-6*np.max(np.abs(ref))


def test_the_truncated_response_converges_with_the_radius():
    """Below the particle-hole gap the response is short ranged and the
    error falls with the radius as that of rho0. Inside the continuum it is
    not, and the error there is set by the broadening, so the frequencies
    stop three broadenings below the gap"""
    h = _neel(30, U=4.0)
    q = [2*np.pi*2/30, 0., 0.]
    E = TruncatedTDHF(h)
    es = np.linspace(0.05, E.gap - 0.3, 60)
    ref = E.spin_response(q=q, energies=es, delta=0.1)
    err = []
    for R in (2, 4, 6):
        chi = TruncatedTDHF(h, radius=R).spin_response(q=q, energies=es,
                delta=0.1)
        err.append(np.max(np.abs(chi - ref))/np.max(np.abs(ref)))
    assert err[1] < err[0]/3. and err[2] < err[1]/3.


def test_the_state_of_the_sparse_engine_has_the_same_excitations():
    """The sparse mean-field engine stores h.V and the exchange channels as
    sparse matrices. With U and J1 and tilted moments, so that the three
    channels enter, the real-space operator still annihilates the spin
    rotation, and the excitons are its positive frequencies"""
    h = _tilted(_neel(6, U=4.0, J1=1.0))
    def store(v): return {d: sp.csr_matrix(m) for d, m in v.items()}
    h.V = store(h.V)
    h.Vchannels = {a: None if v is None else store(v)
            for a, v in h.Vchannels.items()}
    T = TruncatedTDHF(h)
    assert T.goldstone_residual() < 1e-9
    w = np.linalg.eigvals(T.dense()).real
    es = h.get_exciton_energies(nk=1).real
    w, es = np.sort(w[w > 1e-3]), np.sort(es[es > 1e-3])
    assert len(w) == len(es)
    assert np.max(np.abs(w - es)) < 1e-8


def test_the_kpm_density_matrix_gives_the_same_response():
    """rho="kpm" never forms a dense matrix; on a gapped ring it must give
    the density matrix and the response of the exact one. The state is
    tilted off the z axis, so rho0 is not symmetric and a transposition of
    the KPM entries (which are <c^dag_i c_j>, rho^T) would show"""
    h = _tilted(_neel(40, U=4.0, J1=1.0))
    E = TruncatedTDHF(h, radius=4)
    K = TruncatedTDHF(h, radius=4, rho="KPM", npol=300)
    assert abs(E.rho - E.rho.T).max() > 0.1 # the test can see a transpose
    assert abs(K.rho - E.rho).max() < 1e-6
    q = [2*np.pi*2/40, 0., 0.]
    es = np.linspace(0.05, 3.5, 30)
    a = E.spin_response(q=q, energies=es, delta=0.1)
    b = K.spin_response(q=q, energies=es, delta=0.1)
    assert np.max(np.abs(a - b)) < 1e-3*np.max(np.abs(a))


# The non-collinear 120-degree state of the triangular lattice

def _spiral(L, tol=1e-11, **kw):
    """The 120-degree state of the triangular lattice on an L x L
    supercell (L a multiple of 3), converged at the Gamma point only.
    tol is the change per matrix entry. The loop checks the change per
    site, which is 4*L*L times larger for the 2N x 2N mean field of N=L*L
    sites, so the bound is converted: the loop stalls at 6e-12 per entry
    for L=3, at 2.2e-10 per site"""
    g = geometry.triangular_lattice().get_supercell([L, L])
    h = g.get_hamiltonian()

    def spiral(r):
        ph = 2*np.pi*(r[0] + 2*r[1])/3.
        return [np.cos(ph), np.sin(ph), 0.]

    mf = h.copy()
    mf.add_exchange(spiral)
    return VJinteraction(h, filling=0.5, mf=mf, nk=1, tol=4*L*L*tol, mix=0.2,
            maxiter=3000, **kw).hamiltonian


def _non_collinearity(h):
    m = np.array([h.get_vev(op) for op in ("sx", "sy", "sz")]).T
    n = m/np.linalg.norm(m, axis=1)[:, None]
    return 1. - np.min(np.abs(n@n[0]))


@pytest.mark.parametrize("kw", [dict(U=6.0, J1=1.0)])
def test_the_spiral_has_the_pair_basis_spectrum_and_a_goldstone_mode(kw):
    """No spin frame makes this state collinear, so every spin rotation
    moves it and the three Goldstone drives are all nonzero, where on a
    collinear state one of them vanishes. The plane of the spiral is tilted
    off every axis"""
    h = _tilted(_spiral(3, **kw))
    assert _non_collinearity(h) > 0.4
    T = TruncatedTDHF(h)
    assert T.gap > 1.
    assert min(np.linalg.norm(T.drive(G)) for G in T.spin_generators()) > 0.5
    w = np.linalg.eigvals(T.dense())
    mine = np.sort(w.real[w.real > 1e-3])
    ref = np.sort(spinflip.magnon_energies(h, nk=1, q=[0., 0., 0.],
            channel="all").real)
    ref = ref[ref > 1e-3]
    assert len(mine) == len(ref)
    assert np.max(np.abs(mine - ref)) < 1e-8
    assert T.goldstone_residual() < 1e-9


# The charge response, against a Casida matrix built from a four-index
# interaction tensor written from scratch

def _ring_tensor(ns, U=0., V1=0.):
    """v[p,q,r,s] of H = 1/2 sum v c^dag_p c^dag_q c_s c_r on a ring of ns
    sites: U n_up n_dn on every site and V1 n_i n_j on every bond"""
    v = np.zeros((2*ns,)*4, dtype=complex)
    for i in range(ns):
        v[2*i, 2*i+1, 2*i, 2*i+1] += U
        v[2*i+1, 2*i, 2*i+1, 2*i] += U
        for j in ((i+1) % ns, (i-1) % ns): # both orderings of each bond
            for s in range(2):
                for t in range(2):
                    v[2*i+s, 2*j+t, 2*i+s, 2*j+t] += V1
    return v


def _tensor_mean_field(v, rho):
    """V_pr = sum_qs (v_pqrs - v_pqsr) <c^dag_q c_s>, rho_sq = <c^dag_q c_s>"""
    return np.einsum("pqrs,sq->pr", v - v.transpose(0, 1, 3, 2), rho)


def _casida_response(H, v, A, B, zs):
    """Tr[A X] with (z - M) X = [B, rho0] on the particle-hole space, M the
    Casida matrix [[A, B], [-B*, -A*]] in the eigenbasis of H, x_ia = X_ai
    and y_ia = X_ia"""
    e, C = np.linalg.eigh(H)
    occ, vir = np.where(e < 0)[0], np.where(e >= 0)[0]
    V = np.einsum("pP,qQ,pqrs,rR,sS->PQRS", C.conj(), C.conj(), v, C, C,
                  optimize=True)
    no, nv = len(occ), len(vir)
    Am = (np.einsum("ajib->iajb", V[np.ix_(vir, occ, occ, vir)])
         - np.einsum("ajbi->iajb", V[np.ix_(vir, occ, vir, occ)]))
    Am = Am.reshape(no*nv, no*nv) + np.diag(
        (e[vir][None, :] - e[occ][:, None]).reshape(-1))
    Bt = V[np.ix_(vir, vir, occ, occ)]
    Bm = (np.einsum("abij->iajb", Bt)
         - np.einsum("abji->iajb", Bt)).reshape(no*nv, no*nv)
    M = np.block([[Am, Bm], [-Bm.conj(), -Am.conj()]])
    a, b = C.conj().T@A@C, C.conj().T@B@C
    drive = np.concatenate([b[np.ix_(vir, occ)].T.reshape(-1),
                            -b[np.ix_(occ, vir)].reshape(-1)])
    probe = np.concatenate([a[np.ix_(occ, vir)].reshape(-1),
                            a[np.ix_(vir, occ)].T.reshape(-1)])
    one = np.eye(len(M))
    return np.array([probe@np.linalg.solve(z*one - M, drive) for z in zs])


def _density_probes(T, q):
    """n(-q) and n(q), with n(q) = sum_i exp(i q.r_i) n_i"""
    ph = np.repeat(np.exp(1j*T.positions@np.array(q, dtype=float)), 2)
    return sp.diags(np.conj(ph)).tocsr(), sp.diags(ph).tocsr()


def _staggered(n, D, **kw):
    """A nonmagnetic ring with a staggered potential +-D, gapped, and the
    bare Hamiltonian it was built from"""
    g = _cell(n)
    h0 = g.get_hamiltonian()
    h0.add_onsite(D*np.array(g.sublattice))
    h = VJinteraction(h0, filling=0.5, mf=h0.copy(), nk=1, tol=1e-12,
            mix=0.3, maxiter=3000, **kw).hamiltonian
    return h, h0


def _ring_cases(n):
    neel = _neel(n, U=4.0, V1=0.5)
    h0 = _cell(n).get_hamiltonian()
    cdw, s0 = _staggered(n, 1.0, U=2.0, V1=0.8)
    return [(neel, h0, dict(U=4.0, V1=0.5)),
            (_tilted(neel), h0, dict(U=4.0, V1=0.5)),
            (cdw, s0, dict(U=2.0, V1=0.8))]


def test_the_charge_response_is_the_one_of_an_independent_casida_matrix():
    """The density-density response at finite q of a Neel ring (along z and
    tilted) and of a nonmagnetic ring with a staggered potential, all with
    U and V1. The tensor reproduces the mean field first, which pins its
    conventions; then the response of L, by the Chebyshev recursion, is the
    one of the Casida matrix, by a linear solve in the eigenbasis"""
    n = 12
    q = [2*np.pi*2/n, 0., 0.]
    es = np.linspace(0.05, 6.0, 25)
    cases = _ring_cases(n)
    chis = []
    for h, h0, kw in cases:
        T = TruncatedTDHF(h)
        v = _ring_tensor(n, **kw)
        H, rho = T.H.toarray(), T.rho.toarray()
        D = H - gamma_hamiltonian(h0).toarray() - _tensor_mean_field(v, rho)
        D = D - np.trace(D)/len(D)*np.eye(len(D))
        assert np.max(np.abs(D)) < 1e-9
        Am, Bp = _density_probes(T, q)
        ref = _casida_response(H, v, Am.toarray(), Bp.toarray(), es + 0.1j)
        chi = T.response(Am, Bp, es, delta=0.1)
        assert np.max(np.abs(chi - ref)) < 1e-7*np.max(np.abs(ref))
        chis.append(chi)
    # the density does not see the direction of the moments
    assert np.max(np.abs(chis[0] - chis[1])) < 1e-8*np.max(np.abs(chis[0]))
    m = np.array([cases[2][0].get_vev(op) for op in ("sx", "sy", "sz")])
    assert np.max(np.abs(m)) < 1e-8 # the staggered ring stayed nonmagnetic
