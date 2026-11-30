"""Time-dependent Hartree-Fock as an operator on the real-space density
matrix (bsetk/realspace.py).

L[X] = [H, X] + [V[X], rho0] needs no eigenstate of H, so it can act on a
density matrix stored only on the pairs of sites within a few hops. What is
checked here:

  - V[X] is the mean field of the SCF itself: H0 + V[rho0] gives back the
    converged Hamiltonian;
  - with no truncation, the spectrum of L on the pattern is the TDHF
    spectrum of the pair-basis kernel of bsetk/spinflip.py, which shares no
    code with it, for U, U+V1 and an exchange J1, with the moments along z
    and tilted;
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


INTERACTIONS = [dict(U=4.0), dict(U=4.0, V1=0.5), dict(U=4.0, J1=1.0)]


@pytest.mark.parametrize("kw", INTERACTIONS)
def test_the_functional_rebuilds_the_mean_field(kw):
    h = _neel(10, **kw)
    T = TruncatedTDHF(h)
    H0 = gamma_hamiltonian(_cell(10).get_hamiltonian()).toarray()
    D = T.H.toarray() - H0 - T.mean_field(T.rho).toarray()
    D = D - np.trace(D)/len(D)*np.eye(len(D)) # a constant does not matter
    assert np.max(np.abs(D)) < 1e-9


@pytest.mark.parametrize("kw", INTERACTIONS)
@pytest.mark.parametrize("tilt", [False, True])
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


def test_an_unknown_density_matrix_source_lists_the_accepted_ones():
    with pytest.raises(ValueError, match="exact, kpm"):
        TruncatedTDHF(_neel(10, U=4.0), rho="dense")


def test_the_projection_removes_the_complex_frequencies_of_a_ring():
    h = _neel(20, U=4.0)
    plain = np.linalg.eigvals(TruncatedTDHF(h, radius=3,
            project=False).dense())
    proj = np.linalg.eigvals(TruncatedTDHF(h, radius=3).dense())
    assert np.max(np.abs(plain.imag)) > 1e-2
    assert np.max(np.abs(proj.imag)) < 1e-4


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


@pytest.mark.parametrize("kw", [dict(U=8.0), dict(U=6.0, J1=1.0)])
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


def _spiral6():
    return _tilted(_spiral(6, tol=1e-9, U=8.0))


def test_the_projection_keeps_the_spectrum_of_a_truncated_spiral_real():
    """At one hop, without the projection the spectrum has imaginary parts
    of order 0.1, with it none (the 6x6 cell gives the same at one hop and
    keeps 1e-5 at two, see future_development/method_combinations.md)"""
    h = _tilted(_spiral(3, U=8.0))
    plain = np.linalg.eigvals(TruncatedTDHF(h, radius=1,
            project=False).dense())
    proj = np.linalg.eigvals(TruncatedTDHF(h, radius=1).dense())
    assert np.max(np.abs(plain.imag)) > 1e-2
    assert np.max(np.abs(proj.imag)) < 1e-6


def _supercell_q(h):
    """The smallest momentum of the supercell, along its first reciprocal
    vector, in Cartesian units"""
    M = np.array([h.geometry.a1[:2], h.geometry.a2[:2]])
    b = 2*np.pi*np.linalg.inv(M).T[0]
    return [b[0], b[1], 0.]


@pytest.mark.slow
def test_the_truncated_spiral_response_converges_with_the_radius():
    """Below the gap, from one to two hops. On the 6x6 cell three hops
    already hold every pair, so this cell cannot go further. With the exact
    rho0 the projection changes nothing (measured 7e-15), so the reference
    leaves it out, which is seven times faster"""
    h = _spiral6()
    E = TruncatedTDHF(h, project=False)
    q = _supercell_q(h)
    scale = E.spectral_radius()
    es = np.linspace(0.05, E.gap - 0.6, 30)
    ref = E.spin_response(q=q, energies=es, delta=0.2, scale=scale)
    err = []
    for R in (1, 2):
        chi = TruncatedTDHF(h, radius=R).spin_response(q=q, energies=es,
                delta=0.2, scale=scale)
        err.append(np.max(np.abs(chi - ref))/np.max(np.abs(ref)))
    assert err[1] < err[0]/5.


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


@pytest.mark.parametrize("which", [1, 2])
def test_the_truncated_charge_response_converges_with_the_radius(which):
    """Below the particle-hole gap, on the tilted Neel ring and on the
    nonmagnetic staggered one. The charge response has no pole there (on a
    16-site ring no mode below the gap carries a weight above 1e-6 of the
    largest), only the tail of the continuum, whose X is long ranged near
    the gap edge, so
    the frequencies stop at half the gap"""
    n = 24
    h = _ring_cases(n)[which][0]
    E = TruncatedTDHF(h)
    q = [2*np.pi*2/n, 0., 0.]
    Am, Bp = _density_probes(E, q)
    scale = E.spectral_radius()
    es = np.linspace(0.05, 0.5*E.gap, 40)
    ref = E.response(Am, Bp, es, delta=0.2, scale=scale)
    err = []
    for R in (2, 4, 6):
        chi = TruncatedTDHF(h, radius=R).response(Am, Bp, es, delta=0.2,
                scale=scale)
        err.append(np.max(np.abs(chi - ref))/np.max(np.abs(ref)))
    assert err[1] < err[0]/3. and err[2] < err[1]/3.


# Why the Goldstone residual without the projection can vanish at a radius

def _chain_state(n=24, t2=0.3, dimer=0., stag=0., disorder=0., **kw):
    """A collinear state of a ring with first and second neighbour hopping,
    a dimerization of the first one, a staggered potential and a random
    one, converged from a Neel guess and tilted off every axis"""
    g = _cell(n)

    def tij(r1, r2):
        d = np.linalg.norm(r1 - r2)
        if abs(d - 1.) < 1e-3:
            return 1. + dimer*(-1)**int(np.floor(0.5*(r1[0] + r2[0])))
        if abs(d - 2.) < 1e-3: return t2
        return 0.

    h = g.get_hamiltonian(tij=tij)
    pot = stag*np.array(g.sublattice)
    pot = pot + disorder*np.random.default_rng(1).uniform(-1., 1., n)
    h.add_onsite(pot)
    mf = h.copy()
    mf.add_exchange([[0., 0., s] for s in g.sublattice])
    return _tilted(VJinteraction(h, filling=0.5, mf=mf, nk=1, tol=1e-12,
            mix=0.3, maxiter=4000, **kw).hamiltonian)


def test_the_unprojected_goldstone_residual_is_the_dropped_edge():
    """Without the projection, and with the interaction inside the pattern
    (V[rho_R] = V[rho0]), L_R[[G, rho_R]] = -[G, R([H, rho_out])] for every
    spin generator G, with rho_out the entries of rho0 that the pattern
    drops: the residual is only the edge of the ball. Checked on a
    disordered ring, where it does not vanish, with U, V1 and J1"""
    h = _chain_state(disorder=0.3, U=4.0, V1=0.3, J1=0.5)
    E = TruncatedTDHF(h)
    for R in (1, 2):
        T = TruncatedTDHF(h, radius=R, project=False)
        out = sp.csr_matrix(E.rho.toarray() - T.rho.toarray())
        C = T.restrict(T.H@out - out@T.H)
        for G in T.spin_generators():
            lhs = T.apply(T.drive(G))
            rhs = -T.vector(G@C - C@G)
            assert np.linalg.norm(lhs) > 1e-5
            assert np.max(np.abs(lhs - rhs)) < 1e-9


@pytest.mark.parametrize("kw,exact", [
    (dict(U=4.0), True), # Neel with t2
    (dict(U=4.0, J1=1.0), True),
    (dict(U=4.0, stag=0.5), True), # staggered potential: odd-distance spin
    (dict(U=4.0, stag=0.5, J1=1.0), True), # and a spin-dependent t1 bond
    (dict(U=4.0, dimer=0.2), True), # no site inversion, bond inversion
    (dict(U=4.0, disorder=0.3), False), # no symmetry at all
])
def test_the_unprojected_goldstone_residual_vanishes_by_symmetry(kw, exact):
    """With t2 the pattern ends at the even distance 2R. The residual is
    the spin part of R([T, rho_out]) at the distances 2R and 2R-1. The t2
    terms there are differences of two dropped entries one magnetic cell
    apart, and the t1 terms differences of two entries at the odd distance
    2R+1 that start on the two sublattices. A real collinear state with the
    translation by two sites and an inversion makes both vanish at every
    radius; disorder does not"""
    h = _chain_state(**kw)
    res = [TruncatedTDHF(h, radius=R, project=False).goldstone_residual()
            for R in (1, 2, 3)]
    if exact: assert max(res) < 1e-9
    else: assert min(res) > 1e-6


@pytest.mark.parametrize("radius", [3, None])
def test_the_projection_kernel_is_the_explicit_product(radius):
    """The kernel forms only the pattern entries of P X Q + Q X P; it must
    give the restriction of the explicit sparse products, which reach three
    radii. The state is tilted, so rho0 is not symmetric and a P read where
    P^T is meant would show"""
    T = TruncatedTDHF(_tilted(_neel(20, U=4.0, J1=1.0)), radius=radius)
    rng = np.random.default_rng(3)
    x = rng.normal(size=T.size) + 1j*rng.normal(size=T.size)
    X = T.matrix(x)
    ref = T.vector(T.rho@X@T.Q + T.Q@X@T.rho)
    assert np.max(np.abs(T.project_vector(x) - ref)) < 1e-12*np.max(np.abs(ref))
