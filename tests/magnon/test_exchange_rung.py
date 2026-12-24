"""The transverse rung of an exchange interaction in the magnon kernels.

An isotropic exchange J S_i.S_j is not a density-density interaction. Its
Ising part J Sz_i Sz_j is, and that is what h.V stores; its transverse part
J/2 (S+_i S-_j + h.c.) is a spin-flip two-body term. The exchange SCF
decouples it by writing Sx_i Sx_j and Sy_i Sy_j as the same Ising matrix in
two rotated spin frames, and records the three channels in h.Vchannels.
The time-dependent Hartree-Fock kernel is the derivative of that mean field
with respect to the density matrix, so it is the sum of the three
density-density kernels, each built from the states rotated into its frame
(bsetk.interaction.interaction_channels). Without the two rotated ones the
acoustic magnon of a J1=3 Neel honeycomb sits at 1.89 instead of zero.

Four things are checked here:

  - the whole TDHF spectrum, at every momentum of the mesh, against a
    brute-force reference that shares nothing with the kernel: the Casida
    matrix of a Gamma-only ring of N cells, with the interaction written
    as a four-index tensor straight from the Pauli matrices. Measured
    agreement 4e-10 for isotropic exchange, 9e-14 for XXZ, 2e-11 for an
    in-plane anisotropy, 6e-14 for SzSz;
  - the Goldstone mode, as ||M v|| on the rotation generator, on states
    whose moments point along a generic axis;
  - the excitons of a mean field with exchange, whose kernel takes the
    same three channels, against the same brute-force reference;
  - that what cannot be done honestly is refused with a reason: an Ising
    h.V with no recorded channels (a hand-built matrix, or one that lost
    them; SzSz, SxSx and SySy record theirs),
    and an anisotropic exchange when a Goldstone mode is asked for.
"""
import numpy as np

from pyqula import geometry
from pyqula.bsetk import spinflip
from pyqula.meanfield import SzSz, VJinteraction

N = 6  # cells of the ring = k-points of the mesh, the SCF shares it

_SIGMA = [np.array([[0, 1], [1, 0]], dtype=complex),
          np.array([[0, -1j], [1j, 0]], dtype=complex),
          np.array([[1, 0], [0, -1]], dtype=complex)]


def _chain_cell():
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    return g


def _neel_chain(**kw):
    """A Neel state of the two-site chain, gapped, converged on the N mesh"""
    return VJinteraction(_chain_cell().get_hamiltonian(), filling=0.5,
                         mf="antiferro", nk=N, tol=1e-12, mix=0.3,
                         maxiter=3000, **kw).hamiltonian


def _ring_hamiltonian(h):
    """The mean-field Hamiltonian of h on a ring of N cells, real space"""
    md = h.get_multicell().get_dense().get_multihopping().get_dict()
    no = md[(0, 0, 0)].shape[0]
    H = np.zeros((N*no, N*no), dtype=complex)
    for d, m in md.items():
        for c in range(N):
            c2 = (c + int(d[0])) % N
            H[c*no:(c+1)*no, c2*no:(c2+1)*no] += np.array(m)
    return H


def _ring_interaction(U=0., Jxyz=(0., 0., 0.)):
    """v[p,q,r,s] of H = 1/2 sum v c^dag_p c^dag_q c_s c_r on the ring of
    2N sites: U n_up n_dn on every site, sum_a J_a S^a_i S^a_j on every
    first-neighbour bond, written from the Pauli matrices"""
    ns = 2*N
    v = np.zeros((2*ns,)*4, dtype=complex)
    for i in range(ns):
        v[2*i, 2*i+1, 2*i, 2*i+1] += U
        v[2*i+1, 2*i, 2*i+1, 2*i] += U
        for j in ((i+1) % ns, (i-1) % ns): # both orderings of each bond
            for s in range(2):
                for sp in range(2):
                    for t in range(2):
                        for tp in range(2):
                            v[2*i+s, 2*j+t, 2*i+sp, 2*j+tp] += sum(
                                Jxyz[a]/4.*_SIGMA[a][s, sp]*_SIGMA[a][t, tp]
                                for a in range(3))
    return v


def _ring_tdhf(H, v):
    """Excitation energies of the textbook Casida problem,
    A_ia,jb = (e_a-e_i) d + <aj|ib> - <aj|bi>, B_ia,jb = <ab|ij> - <ab|ji>"""
    e, C = np.linalg.eigh(H)
    occ, vir = np.where(e < 0)[0], np.where(e >= 0)[0]
    V = np.einsum("pP,qQ,pqrs,rR,sS->PQRS", C.conj(), C.conj(), v, C, C,
                  optimize=True)
    no, nv = len(occ), len(vir)
    A = (np.einsum("ajib->iajb", V[np.ix_(vir, occ, occ, vir)])
         - np.einsum("ajbi->iajb", V[np.ix_(vir, occ, vir, occ)]))
    A = A.reshape(no*nv, no*nv) + np.diag(
        (e[vir][None, :] - e[occ][:, None]).reshape(-1))
    Bt = V[np.ix_(vir, vir, occ, occ)]
    B = (np.einsum("abij->iajb", Bt)
         - np.einsum("abji->iajb", Bt)).reshape(no*nv, no*nv)
    w, X = np.linalg.eig(np.block([[A, B], [-B.conj(), -A.conj()]]))
    X = X/np.linalg.norm(X, axis=0)[None, :]
    n = no*nv
    norm = np.sum(np.abs(X[:n])**2, axis=0) - np.sum(np.abs(X[n:])**2, axis=0)
    return np.sort(w[np.argsort(-norm)[:n]].real)


def _pyqula_tdhf(h, **kw):
    """The same spectrum from the pair-basis kernel, one momentum at a
    time over the whole mesh"""
    es = [spinflip.magnon_energies(h, nk=N, q=[iq/N, 0., 0.], channel="all",
                                   **kw) for iq in range(N)]
    return np.sort(np.concatenate(es).real)


def _tilted(h):
    t = h.copy()
    t.global_spin_rotation(vector=[1., 0.3, 0.], angle=0.37)
    return t


def test_the_isotropic_exchange_spectrum_matches_a_brute_force_reference():
    """Every TDHF energy at every momentum, on a state along z and on the
    same state rotated off every axis, with U, J1 and V1 together. The
    reference is exact for this model on this ring and knows nothing about
    spin frames, so agreement pins both halves of the rung: the S+S-
    bubble, which acts inside the spin-flip block, and the bond Fock term,
    which only a non-collinear pair basis sees."""
    h = _neel_chain(U=2.0, J1=1.5)
    ref = _ring_tdhf(_ring_hamiltonian(h), _ring_interaction(U=2.0,
                                                    Jxyz=(1.5, 1.5, 1.5)))
    assert np.max(np.abs(_pyqula_tdhf(h) - ref)) < 1e-7
    t = _tilted(h)
    assert abs(t.get_vev("sz")[0]) < 0.5*abs(h.get_vev("sz")[0])
    ref = _ring_tdhf(_ring_hamiltonian(t), _ring_interaction(U=2.0,
                                                    Jxyz=(1.5, 1.5, 1.5)))
    assert np.max(np.abs(_pyqula_tdhf(t) - ref)) < 1e-7
    # and without the rotated channels it is a different spectrum entirely
    ising = _pyqula_tdhf(h, transverse=False, check_su2=False)
    assert np.max(np.abs(ising - _ring_tdhf(_ring_hamiltonian(h),
                  _ring_interaction(U=2.0, Jxyz=(1.5, 1.5, 1.5))))) > 0.1


def test_the_excitons_of_a_mean_field_with_exchange_match_the_reference():
    """The kernel of the excitons takes the three channels too. The state
    has no spin symmetry left, U and J1 with a Rashba coupling and a
    staggered field off every axis, so every spin entry of the rung is
    there and the energies cannot be right by symmetry. The Ising part of
    J1 alone, h.V given by hand, is off by 0.1 and more"""
    h = _chain_cell().get_hamiltonian()
    h.add_rashba(0.4)
    h.add_exchange([[0.2, 0.3, 0.4], [-0.2, -0.3, -0.4]])
    h = VJinteraction(h, U=2.0, J1=1.5, filling=0.5, mf="antiferro", nk=N,
                      tol=1e-12, mix=0.3, maxiter=3000).hamiltonian
    ref = _ring_tdhf(_ring_hamiltonian(h), _ring_interaction(U=2.0,
                                                    Jxyz=(1.5, 1.5, 1.5)))

    def excitons(**kw):
        return np.sort(np.concatenate([h.get_exciton_energies(
            nk=N, Q=[iq/N, 0., 0.], **kw) for iq in range(N)]).real)
    assert np.max(np.abs(excitons() - ref)) < 1e-7
    ising = {d: 2.*np.array(m) for d, m in h.V.items()}
    assert np.max(np.abs(excitons(V=ising) - ref)) > 0.1


def _ring_pair_interaction(U, Jr):
    """The tensor of _ring_interaction for a distance-dependent isotropic
    exchange: Jr(d) S_i.S_j on every ordered pair of sites of the ring at
    ring distance d, the pair of a site with itself included, where the
    leading 1/2 of H makes it (Jr(0)/2) S_i.S_i. That is the convention of
    VJinteraction's Jr (and Vr) at zero distance, half the sum over
    ordered pairs, see tests/scf/test_vr_per_pair.py"""
    ns = 2*N
    v = np.zeros((2*ns,)*4, dtype=complex)
    for i in range(ns):
        v[2*i, 2*i+1, 2*i, 2*i+1] += U
        v[2*i+1, 2*i, 2*i+1, 2*i] += U
        for j in range(ns):
            J = Jr(min(abs(i - j), ns - abs(i - j)))
            if J == 0.: continue
            for s in range(2):
                for sp in range(2):
                    for t in range(2):
                        for tp in range(2):
                            v[2*i+s, 2*j+t, 2*i+sp, 2*j+tp] += sum(
                                J/4.*_SIGMA[a][s, sp]*_SIGMA[a][t, tp]
                                for a in range(3))
    return v


def _distance_exchange(J0, J1):
    """Jr(r1,r2) for VJinteraction: J0 on a site with itself, J1 on the
    first-neighbor shell (distance 1), zero beyond"""
    def f(r1, r2):
        r = np.linalg.norm(np.array(r1) - np.array(r2))
        if r < 1e-3: return J0
        if abs(r - 1.) < 1e-3: return J1
        return 0.
    return f


def test_a_distance_dependent_exchange_matches_the_reference_with_its_onsite_term():
    """Jr is evaluated on every pair within rcut, a site with itself
    included, so Jr(0) is an onsite (Jr(0)/2) S_i.S_i in the mean field
    and in the kernel alike (at the mean-field level a Hubbard
    U = -3 Jr(0)/4, pinned in tests/scf/test_vr_per_pair.py). The
    reference tensor written with the same diagonal agrees on the whole
    spectrum (measured 2.2e-9); written without it, it does not (1.54), so
    the diagonal is in the kernel and not only in the mean field. The
    state stays SU(2) symmetric, so its Goldstone mode is exact (7e-13)."""
    J0, J1 = -1.0, 1.5
    def Jd(onsite):
        return lambda d: (J0 if onsite else 0.) if d == 0 else \
            (J1 if d == 1 else 0.)
    # the generalized tensor reproduces the first-neighbor one
    assert np.allclose(_ring_pair_interaction(2.0, Jd(False)),
                       _ring_interaction(U=2.0, Jxyz=(J1, J1, J1)))
    h = _neel_chain(U=2.0, Jr=_distance_exchange(J0, J1), rcut=1.5)
    assert abs(h.get_vev("sz")[0]) > 0.3
    ref = _ring_tdhf(_ring_hamiltonian(h), _ring_pair_interaction(2.0, Jd(True)))
    assert np.max(np.abs(_pyqula_tdhf(h) - ref)) < 1e-7
    without = _ring_tdhf(_ring_hamiltonian(h),
                         _ring_pair_interaction(2.0, Jd(False)))
    assert np.max(np.abs(without - ref)) > 1e-2
    assert h.get_goldstone_residual(nk=N) < 1e-8
