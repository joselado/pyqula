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
  - the truncated KPM density matrix gives the response of the exact one.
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
