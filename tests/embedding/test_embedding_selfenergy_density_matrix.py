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


@pytest.mark.parametrize("n", [1, 2])
def test_the_selfenergy_of_a_periodic_crystal_is_in_every_cell(n):
    """A chain with -0.5i on every site, in cells of one and of two sites.
    The Bloch Hamiltonian is one number, 0.4 + 2cos(k) - 0.5i, so the LDOS
    is a k-average of its Green's function, and the occupation the same
    average of the logarithm in _exact_rho"""
    h = geometry.chain().get_supercell(n).get_hamiltonian(has_spin=False)
    h.add_onsite(0.4)
    eh = embed_hamiltonian(h, selfenergy=-0.5j*np.identity(n))
    A = 0.4 + 2.*np.cos(2.*np.pi*np.arange(1000)/1000) - 0.5j
    ldos = eh.get_ldos(energy=0.7, delta=DEFAULT, write=False)[1]
    exact = -np.mean(1./(0.7 + 1j*DEFAULT - A)).imag/np.pi
    assert np.max(np.abs(ldos - exact)) < 1e-6
    dm = np.array(eh.get_density_matrix(delta=DEFAULT, emin=EMIN))
    exact = -np.mean(np.log(-A) - np.log(EMIN - A)).imag/np.pi
    assert np.max(np.abs(np.diag(dm) - exact)) < 1e-5


# ---------------------------------------- the damping of the holes (Nambu)

def _nambu_pair(pairing=0.):
    """A spinful chain of 8 sites, normal and in the Nambu basis"""
    g = geometry.chain().get_supercell(8)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.3)
    hb = h.copy()
    hb.setup_nambu_spinor()
    if pairing != 0.:
        hb.add_swave(pairing)
    return h, hb


def _dos(eb, e, delta=1e-3):
    return -np.trace(_dense(eb.get_gf(energy=e, delta=delta))).imag/np.pi


# a real damping, a complex number (a damping and a level shift) and the
# selfenergy -i f(z) = 0.8/(z - 0.5 + 0.6i) of a level
BOUNDARIES = [0.5, 0.4+0.3j, lambda z: 0.8j/(z-0.5+0.6j)]


@pytest.mark.parametrize("se", BOUNDARIES)
def test_a_lead_damps_the_holes_of_a_nambu_hamiltonian(se):
    """Without pairing the Nambu Hamiltonian is the normal state counted
    twice, once as electrons and once as holes, so its density of states
    at E is the normal one at E plus the one at -E, whatever the
    selfenergy. The hole selfenergy is -conj(Sigma(-E)), a damping again
    and not a gain"""
    h, hb = _nambu_pair()
    en, eb = (embedding.Embedding(x, selfenergy=se) for x in (h, hb))
    for e in (0., 0.5, -1.1):
        assert abs(_dos(eb, e) - _dos(en, e) - _dos(en, -e)) < 1e-8
    # with pairing the spectral function is positive
    h, hb = _nambu_pair(pairing=0.3)
    g = _dense(embedding.Embedding(hb, selfenergy=se).get_gf(energy=0.5,
            delta=1e-3))
    assert np.min(np.linalg.eigvalsh(1j*(g-g.conj().T))) > 0.


@pytest.mark.parametrize("kwargs", [dict(mode="metal"),
                                    dict(mode="semimetal", zero=0.4)])
def test_the_metallic_leads_damp_the_holes(kwargs):
    """the same count for the selfenergies built from a potential"""
    h, hb = _nambu_pair()
    pot = lambda r: 0.4 if r[0] < 0. else 0.1
    en, eb = (embed_hamiltonian(x, selfenergy=
            embedding.get_selfenergy_from_potential(x, pot, **kwargs))
            for x in (h, hb))
    for e in (0.2, 0.5):
        assert abs(_dos(eb, e) - _dos(en, e) - _dos(en, -e)) < 1e-8
