"""Density matrices of embedded systems with a given selfenergy.

get_dm integrates the Green's function on two semicircles, the upper one
with delta>0 and the lower one with delta<0, and closes them with two
vertical segments at the Fermi energy and at emin. The lower semicircle
needs the advanced selfenergy, the Hermitian conjugate of the retarded
one, or the poles of the lower function sit inside the lower contour.

The oracle shares nothing with the contour. For a constant selfenergy
G(E) = (E - A)^-1 with A = H + Sigma a constant non-Hermitian matrix whose
spectrum lies in the lower half plane, so the real-axis integral is exact,
int_emin^0 (E - A)^-1 dE = log(-A) - log(emin - A), with no branch cut
crossed since E - A keeps its spectrum in the upper half plane. A
selfenergy c/(E - p) with p in the lower half plane is the one of a level
at p coupled by sqrt(c), so the same formula holds for the larger matrix
with that level, projected on the system."""
import numpy as np
import pytest
import scipy.linalg as sla

from pyqula import geometry
from pyqula import embedding
from pyqula.embeddingtk.embedded import embed_hamiltonian

DELTA = 5e-2
EMIN = -10.


def _exact_rho(A, n, emin=EMIN):
    """rho = int_emin^0 dE i(G - G^dagger)/2pi on the first n indices,
    G(E) = (E - A)^-1, from the matrix logarithm"""
    assert np.max(np.linalg.eigvals(A).imag) < 0. # causal, see the docstring
    iden = np.identity(A.shape[0])
    r = (sla.logm(-A) - sla.logm(emin*iden - A))[:n, :n]
    return 1j*(r - r.conj().T)/(2*np.pi)


def _with_levels(H, sites, c, p):
    """H with one level at the complex energy p on each of sites, coupled
    by sqrt(c), so that the selfenergy on those sites is c/(E - p)"""
    n, m = H.shape[0], len(sites)
    A = np.zeros((n+m, n+m), dtype=np.complex128)
    A[:n, :n] = H
    for j, s in enumerate(sites):
        A[s, n+j] = A[n+j, s] = np.sqrt(c)
        A[n+j, n+j] = p
    return A


def _finite_chain(n):
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.3*np.cos(r[0])) # breaks particle-hole symmetry
    return h


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def _edges(n, value):
    """value on the two end sites of a chain of n sites"""
    return np.diag([value] + [0.]*(n-2) + [value])


DEFAULT = 1e-2 # the default delta of get_dm and Embedding (Embedded_Hamiltonian has 1e-4)
BOUND = 1e-6 # at delta=1e-2; the ends to first order gave 2e-5 to 3e-5


def test_boundary_constant_selfenergy_density_matrix_is_exact():
    """Embedding(h, selfenergy=1.0) puts -1i on the two end sites. It used
    the retarded selfenergy on the lower contour too, which made the
    diagonal 0.603 instead of 0.508 at the ends of the chain, and with the
    ends of the contour to first order it was 2.4e-5 off at the default
    delta. It must be Hermitian and equal to the exact density matrix"""
    h = _finite_chain(6)
    eb = embedding.Embedding(h, selfenergy=1.0)
    dm = np.array(eb.get_density_matrix(emin=EMIN))
    exact = _exact_rho(_dense(h.intra) + _edges(6, -1j), 6)
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-6
    assert np.max(np.abs(dm.T - exact)) < BOUND


P = 0.5 - 0.6j # the pole of the callable selfenergies below


def _chain_with_levels_rho():
    """exact density matrix of the chain of 6 sites with a level at P
    coupled by sqrt(0.8) to each end, so Sigma = 0.8/(E - P) on the ends"""
    h = _finite_chain(6)
    return h, _exact_rho(_with_levels(_dense(h.intra), [0, 5], 0.8, P), 6)


def test_boundary_callable_of_the_energy_alone_is_exact():
    """The boundary embedding with a retarded selfenergy of the energy
    alone. It was called at each contour point z without the i delta, next
    to G(z + i delta), and was off by 7e-4 at delta=1e-2; it is now called
    at z + i delta and gives the exact density matrix"""
    h, exact = _chain_with_levels_rho()
    eb = embedding.Embedding(h, selfenergy=lambda e: 1j*0.8/(e - P))
    dm = np.array(eb.get_density_matrix(delta=DEFAULT, emin=EMIN))
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-6
    assert np.max(np.abs(dm.T - exact)) < BOUND


def test_callable_of_the_energy_alone_is_exact_in_embed_hamiltonian():
    """the same selfenergy as a matrix callable of energy= alone in
    embed_hamiltonian; it was off by 7e-4 at delta=1e-2"""
    h, exact = _chain_with_levels_rho()
    se = lambda energy=0., **kwargs: _edges(6, 1.)*0.8/(energy - P)
    eh = embed_hamiltonian(h, selfenergy=se)
    dm = np.array(eh.get_density_matrix(delta=DEFAULT, emin=EMIN))
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-6
    assert np.max(np.abs(dm.T - exact)) < BOUND


@pytest.mark.parametrize("delta", [5e-2, 1e-2, 1e-3])
def test_a_callable_of_the_energy_alone_equals_one_that_names_delta(delta):
    """a callable of the energy alone is handed z + i delta, and one that
    names delta is handed z and delta and adds i delta itself, so the two
    give one density matrix at every delta, in both embeddings, whatever
    the error of the ends of the contour"""
    h = _finite_chain(6)
    alone = lambda energy=0., **kwargs: _edges(6, 1.)*0.8/(energy - P)
    named = lambda energy=0., delta=0., **kwargs: \
            _edges(6, 1.)*0.8/(energy + 1j*delta - P)
    dms = [np.array(embed_hamiltonian(h, selfenergy=se).get_density_matrix(
            delta=delta, emin=EMIN)) for se in [alone, named]]
    assert np.max(np.abs(dms[0] - dms[1])) < 1e-12
    alone = lambda e: 1j*0.8/(e - P)
    named = lambda e, delta=0.: 1j*0.8/(e + 1j*delta - P)
    dms = [np.array(embedding.Embedding(h, selfenergy=se).get_density_matrix(
            delta=delta, emin=EMIN)) for se in [alone, named]]
    assert np.max(np.abs(dms[0] - dms[1])) < 1e-12


def _by_hand_gf(h, e, d):
    """(z - H - Sigma(z))^-1 at z = e + i d, with the selfenergy at the
    same height as G0"""
    z = e + 1j*d
    sigma = _edges(6, 1.)*0.8/(z - P)
    return np.linalg.inv(z*np.identity(6) - _dense(h.intra) - sigma)


def test_the_selfenergy_sits_at_the_height_of_g0_at_real_energies():
    """get_gf, get_ldos and get_kdos of embed_hamiltonian take the
    selfenergy at the delta of the G0 it is added to: the default of
    Hamiltonian.get_gf (1e-5), of get_A (1e-3) and of get_gk_gen (1e-3),
    or the delta given. A callable of the energy alone and its twin that
    names delta agree, and both equal the Green's function by hand"""
    h = _finite_chain(6)
    alone = lambda energy=0., **kwargs: _edges(6, 1.)*0.8/(energy - P)
    named = lambda energy=0., delta=0., **kwargs: \
            _edges(6, 1.)*0.8/(energy + 1j*delta - P)
    ehs = [embed_hamiltonian(h, selfenergy=se) for se in [alone, named]]
    for e in [-0.4, 0.3]:
        for kw, d in [({}, 1e-5), ({"delta": 2e-2}, 2e-2)]:
            gs = [_dense(eh.get_gf(energy=e, **kw)) for eh in ehs]
            assert np.max(np.abs(gs[0] - gs[1])) < 1e-12
            assert np.max(np.abs(gs[0] - _by_hand_gf(h, e, d))) < 1e-10
        for kw, d in [({}, 1e-3), ({"delta": 2e-2}, 2e-2)]:
            ls = [eh.get_ldos(energy=e, write=False, **kw)[1] for eh in ehs]
            assert np.max(np.abs(ls[0] - ls[1])) < 1e-12
            g = _by_hand_gf(h, e, d)
            a = np.diag(1j*(g - g.conj().T)/(2*np.pi)).real
            assert np.max(np.abs(ls[0] - a)) < 1e-10
    es = np.array([-0.4, 0.3])
    for kw, d in [({}, 1e-3), ({"delta": 2e-2}, 2e-2)]:
        ks = [eh.get_kdos(energies=es, kpath=[[0., 0., 0.]], write=False,
                          **kw)[2] for eh in ehs]
        assert np.max(np.abs(ks[0] - ks[1])) < 1e-12
        ref = [-np.trace(_by_hand_gf(h, e, d)).imag for e in es]
        assert np.max(np.abs(ks[0] - ref)) < 1e-10


class _CallableObject():
    def __call__(self, energy=0., **kwargs): return energy


def test_which_callables_name_delta():
    """a parameter named delta, positional-or-keyword or keyword-only,
    names it; a bare **kwargs, a positional-only delta, a callable object
    without it and a signature that cannot be read do not"""
    from pyqula.embeddingtk.selfenergies import names_delta
    def keyword_only(energy=0., *, delta=0.): return energy
    def positional_only(energy, delta, /): return energy
    assert names_delta(lambda energy, delta: energy)
    assert names_delta(keyword_only)
    assert not names_delta(lambda energy=0., **kwargs: energy)
    assert not names_delta(lambda e: e)
    assert not names_delta(positional_only)
    assert not names_delta(_CallableObject())
    assert not names_delta(np.sin) # a ufunc, no readable signature


def test_the_signature_is_read_once(monkeypatch):
    """whether a callable names delta is read when it is wrapped, at the
    construction of the embedding, not at every energy"""
    from pyqula.embeddingtk import selfenergies
    calls = []
    original = selfenergies.names_delta
    def counting(f):
        calls.append(f)
        return original(f)
    monkeypatch.setattr(selfenergies, "names_delta", counting)
    h = _finite_chain(6)
    eh = embed_hamiltonian(h,
            selfenergy=lambda energy=0., **kwargs: _edges(6, 1.)*0.8/(energy - P))
    eb = embedding.Embedding(h, selfenergy=lambda e: 1j*0.8/(e - P))
    assert len(calls) == 2
    for e in [-0.3, 0.2]:
        for d in [1e-2, -1e-2]:
            eh.get_gf(energy=e, delta=d)
            eb.get_gf(energy=e, delta=d)
    assert len(calls) == 2


def test_boundary_selfenergy_agrees_with_the_same_matrix_selfenergy():
    """The boundary selfenergy of Embedding and the same matrix handed to
    embed_hamiltonian are two routes to one density matrix."""
    h = _finite_chain(6)
    eb = embedding.Embedding(h, selfenergy=0.7)
    dm1 = np.array(eb.get_density_matrix(delta=DELTA, emin=EMIN))
    sigma = 0.7*_dense(eb.boundary_embedding_generator) # -0.7i on the edges
    dm2 = np.array(embed_hamiltonian(h, selfenergy=sigma).get_density_matrix(
            delta=DELTA, emin=EMIN))
    assert np.max(np.abs(dm1 - dm2)) < 1e-6


def test_complex_hermitian_selfenergy_gives_the_exact_density_matrix():
    """A matrix selfenergy Lam - i Gam with Lam complex Hermitian (the shape
    of a lead selfenergy with spin-orbit coupling or a flux) was conjugated
    element-wise on the lower contour instead of Hermitian conjugated, which
    left the density matrix non-Hermitian by 0.1. It must be Hermitian and
    equal to the exact density matrix at delta=1e-2"""
    h = _finite_chain(4)
    rng = np.random.default_rng(1)
    p = rng.random((4, 4))
    lam = 0.4j*(p - p.T) # Hermitian and purely imaginary, so conj(lam) = -lam
    sigma = lam - 1j*np.diag([0.5, 0., 0., 0.5])
    eh = embed_hamiltonian(h, selfenergy=sigma)
    dm = np.array(eh.get_density_matrix(delta=DEFAULT, emin=EMIN))
    exact = _exact_rho(_dense(h.intra) + sigma, 4)
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-6
    assert np.max(np.abs(dm.T - exact)) < BOUND


def test_a_defect_with_a_boundary_selfenergy_is_refused():
    """with selfenergy= the boundary embedding is built from h alone, so a
    defect m used to be dropped silently (bug_audit_6.md #12)"""
    h = _finite_chain(6)
    hd = h.copy()
    hd.add_onsite(0.5)
    with pytest.raises(ValueError, match="not both"):
        embedding.Embedding(h, m=hd, selfenergy=1.)


def _flake_without_time_reversal():
    """honeycomb flake with a Haldane coupling, an exchange field and
    Rashba coupling, and the edge sites at the largest |x| as the lead"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_haldane(0.1)
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_rashba(0.2)
    xm = np.max(np.abs(g.r[:, 0]))
    edge = lambda r: 1.0 if abs(abs(r[0]) - xm) < 1e-6 else 0.
    return h, edge


def test_semimetal_spectral_function_with_broken_time_reversal():
    """the semimetal selfenergy returned the retarded one for both signs
    of delta, so i(G^R-G^A)/2pi was zero; the advanced side is the
    Hermitian conjugate, whatever the symmetries of the Hamiltonian
    (bug_audit_6.md #13)"""
    from pyqula.embeddingtk.embedded import get_A
    h, edge = _flake_without_time_reversal()
    se = embedding.get_selfenergy_from_potential(h, edge, mode="semimetal")
    eh = embed_hamiltonian(h, selfenergy=se)
    for e in [0.3, -0.7]:
        A = get_A(eh, energy=e, delta=1e-3)
        gr = _dense(eh.get_gf(energy=e, delta=1e-3))
        ref = -np.trace(gr).imag/np.pi
        assert ref > 0.1
        assert abs(np.trace(A).real - ref) < 1e-10
        assert np.max(np.abs(A - np.conjugate(A.T))) < 1e-10


def test_the_semimetal_selfenergy_reads_the_real_energy():
    """the semimetal selfenergy -i Gamma |E| names delta, so it is handed
    the real energy and not E + i delta, whose modulus would smooth it"""
    from pyqula.embeddingtk.embedded import object2selfenergy
    h, edge = _flake_without_time_reversal()
    se = embedding.get_selfenergy_from_potential(h, edge, mode="semimetal")
    metal = embedding.get_selfenergy_from_potential(h, edge, mode="metal")
    f = object2selfenergy(se, h)
    for e in [0.3, -0.7]:
        assert np.max(np.abs(_dense(f(energy=e, delta=1e-2))
                             - _dense(metal)*abs(e))) < 1e-14


def test_density_matrix_refuses_the_non_analytic_semimetal_selfenergy():
    """the contour of the density matrix needs a selfenergy analytic in
    the upper half plane; -i Gamma |E| is not, and gave entries off by 0.3"""
    h, edge = _flake_without_time_reversal()
    se = embedding.get_selfenergy_from_potential(h, edge, mode="semimetal")
    with pytest.raises(NotImplementedError, match="analytic"):
        embed_hamiltonian(h, selfenergy=se).get_density_matrix()


def test_analytic_callable_selfenergy_gives_the_exact_density_matrix():
    """a callable is the retarded selfenergy, continued below the real
    axis as Sigma(z^*)^dagger, the same contract as the boundary
    embedding; before, the retarded one was used on the lower contour.
    Here Sigma(z) = Gamma 0.8/(z - 0.5 + 0.6i), with its pole in the lower
    half plane, so analytic above it, taken at the complex energy
    E + i delta of the Green's function. It is the selfenergy of a level
    at 0.5 - 0.6i coupled by sqrt(0.8) to each end site"""
    h = _finite_chain(6)
    p = 0.5 - 0.6j
    se = lambda energy=0., delta=0., **kwargs: \
            _edges(6, 1.)*0.8/(energy + 1j*delta - p)
    eh = embed_hamiltonian(h, selfenergy=se)
    dm = np.array(eh.get_density_matrix(delta=DEFAULT, emin=EMIN))
    exact = _exact_rho(_with_levels(_dense(h.intra), [0, 5], 0.8, p), 6)
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-6
    assert np.max(np.abs(dm.T - exact)) < BOUND


def test_boundary_embedding_refuses_a_non_analytic_callable():
    """one contract for both embeddings: a callable marked analytic=False
    is refused by the density matrix of the boundary embedding too"""
    se = lambda e: abs(e) # |E| has no analytic continuation
    se.analytic = False
    eb = embedding.Embedding(_finite_chain(6), selfenergy=se)
    with pytest.raises(NotImplementedError, match="analytic"):
        eb.get_density_matrix(delta=DELTA, emin=EMIN)
