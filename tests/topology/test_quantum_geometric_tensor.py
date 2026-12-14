import numpy as np
import pytest

from pyqula import geometry
from pyqula import topology


def _haldane_model(has_spin=False, t2=0.2):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=has_spin)
    h.add_haldane(t2)
    # For t2=0.2 the (unshifted) direct gap is exactly [-0.9,0.9] at every
    # k, closing only in the t2->0 limit; shift_fermi(0.3) leaves a safe
    # 0.6 margin to either edge everywhere in the BZ. (A larger shift such
    # as 0.9 would put E=0 exactly AT the lower band's own edge at the K
    # point -- fragile: whether that borderline k-point then counts as
    # occupied or not is left to floating-point noise.)
    h.shift_fermi(0.3) # put the Fermi level safely mid-gap
    return h


# --- independent oracles ------------------------------------------------
# Everything below builds the Bloch Hamiltonian of either gauge from
# h.get_hk_gen() and the geometry alone, without any of qgt.py's code.

def _orbital_fractions(h):
    """Fractional coordinates of every orbital along the periodic lattice
    vectors, from a least-squares solve of r = sum_i f_i a_i (the site index
    is the slowest one in pyqula's basis)"""
    g = h.geometry
    A = np.array([g.a1, g.a2, g.a3][:h.dimensionality])
    f = np.linalg.lstsq(A.T, np.array(g.r).T, rcond=None)[0].T
    return np.repeat(f, h.intra.shape[0]//len(g.r), axis=0)


def _bloch_generator(h, gauge):
    """k -> H(k) in the requested gauge: hk_gen itself for "lattice", and
    D^dag H D with D = diag(exp(2 pi i k.f_j)) for "atomic", i.e. every
    hopping carrying the full bond vector R + f_j - f_i in its phase"""
    hk = h.get_hk_gen()
    from pyqula import algebra
    if gauge == "lattice":
        return lambda k: np.asarray(algebra.todense(hk(k)))
    f = _orbital_fractions(h)
    dim = h.dimensionality
    def hka(k):
        ph = np.exp(2j*np.pi*(f@np.array(k, dtype=float)[:dim]))
        return np.conj(ph)[:, None]*np.asarray(algebra.todense(hk(k)))*ph[None, :]
    return hka


def _projector_fd(h, k0, occ, gauge, dk=1e-5):
    """P d_iP d_jP P by a central finite difference of the projector on the
    bands occ, in reduced k, in the requested gauge"""
    hk = _bloch_generator(h, gauge)
    def P(k):
        w = np.linalg.eigh(hk(k))[1][:, occ]
        return w@w.conj().T
    dim = h.dimensionality
    k0 = np.array(k0, dtype=float)
    dP = [(P(k0 + dk*e) - P(k0 - dk*e))/(2*dk) for e in np.eye(3)[:dim]]
    P0 = P(k0)
    return np.array([[P0@dP[i]@dP[j]@P0 for j in range(dim)]
                     for i in range(dim)])


def _cartesian_qgt(h, K, occ, gauge="atomic"):
    """Abelian tensor at the Cartesian k-point K, in Cartesian components:
    k_i = a_i.K/(2 pi) and Q_cart = J Q_red J^T with J[a,i] = a_i[a]/(2 pi)"""
    g = h.geometry
    dim = h.dimensionality
    A = np.array([g.a1, g.a2, g.a3][:dim])[:, :dim]
    kr = list(A@np.array(K)/(2*np.pi)) + [0.]*(3 - dim)
    J = A.T/(2*np.pi)
    Q = topology.quantum_geometric_tensor(h, k=kr, occ_idxs=occ, gauge=gauge)
    return J@Q@J.T


# --- models with degenerate multiplets ----------------------------------

def _kane_mele():
    """Inversion and time reversal: every band is an exact Kramers pair at
    every k, so the solver picks an arbitrary basis of the occupied pair
    everywhere, high-symmetry points included"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    ks = [[0.31, 0.17, 0.], [0., 0., 0.], [0.5, 0., 0.], [1/3., 1/3., 0.]]
    return h, [0, 1], ks


_MODELS = {"kane_mele": _kane_mele}


# --- tests ---------------------------------------------------------------

@pytest.mark.parametrize("gauge", ["atomic"])
def test_qgt_chern_matches_wilson_loop(tmp_path, monkeypatch, gauge):
    """Integrating the xy component of the Berry curvature obtained from
    the new sum-over-states quantum geometric tensor over the BZ must
    reproduce the Chern number of the (already tested) independent
    Fukui-Hatsugai-Suzuki Wilson-loop implementation, topology.chern --
    both in the trivial (C=0) and Haldane-gapped (C=+-1) cases, here in the
    atomic gauge (the Berry curvatures of the two gauges differ by the curl
    of a periodic function, so their integrals agree).

    Uses the same 2x2 supercell as test_haldane_chern.py's trivial case:
    on the bare (un-supercelled) honeycomb lattice with no Haldane flux the
    two bands touch at the Dirac points, which are exactly degenerate
    (gapless) -- both the Wilson-loop and the sum-over-states Kubo formula
    are ill-defined there, so this is not actually a fair trivial-model
    comparison; the supercell sidesteps that (as the existing Haldane
    Chern-number test already relies on)."""
    monkeypatch.chdir(tmp_path) # topology.chern writes *.OUT files to cwd
    g = geometry.honeycomb_lattice().get_supercell(2)
    occ_idxs = list(range(8)) # bands 0-7, the spinful lower manifold
                               # (passed explicitly here, not relying on
                               # the E<0 default)

    h_trivial = g.get_hamiltonian() # has_spin=True, as in test_haldane_chern.py
    c_wilson_triv = topology.chern(h_trivial, nk=8)
    c_qgt_triv = topology.chern_from_qgt(h_trivial, nk=8, occ_idxs=occ_idxs,
                                         gauge=gauge)
    assert abs(round(c_wilson_triv)) == 0
    assert abs(c_qgt_triv) < 1e-2

    h = g.get_hamiltonian()
    h.add_haldane(0.2)
    c_wilson = topology.chern(h, nk=8)
    c_qgt = topology.chern_from_qgt(h, nk=8, occ_idxs=occ_idxs, gauge=gauge)
    assert abs(round(c_wilson) - c_wilson) < 1e-6
    assert round(c_wilson) != 0
    assert np.isclose(c_qgt, c_wilson, atol=1e-2)


@pytest.mark.parametrize("gauge", ["atomic"])
@pytest.mark.parametrize("model", sorted(_MODELS))
def test_qgt_nonabelian_is_the_projector_derivative(model, gauge):
    """The orbital-basis tensor is P d_iP d_jP P, with P the projector on
    the chosen bands, in the Bloch basis of the chosen gauge, and d_i the
    derivative in reduced k. Check it against a finite difference of P
    built directly from the eigenvectors, on the Kane-Mele model, whose
    subspace is an exact Kramers pair at every k, high-symmetry points
    included. The finite difference only ever sees P, so no
    choice of basis inside a multiplet enters it."""
    h, occ, ks = _MODELS[model]()
    qmax = 0.
    for k in ks:
        Q = topology.quantum_geometric_tensor(h, k=k, occ_idxs=occ,
                                              non_abelian=True, gauge=gauge)
        Q_fd = _projector_fd(h, k, occ, gauge)
        qmax = max(qmax, np.max(np.abs(Q_fd)))
        assert np.max(np.abs(Q - Q_fd)) < 1e-6*max(1., np.max(np.abs(Q_fd)))
    assert qmax > 1e-3 # the premise: a nonzero tensor somewhere


@pytest.mark.parametrize("valley", [1])
def test_qgt_massive_dirac_point(valley):
    """At the Dirac points of the honeycomb lattice with a sublattice mass m
    the Bloch Hamiltonian is exactly H = v (tau q_x s_x + q_y s_y) + m s_z
    to linear order in q, with v = 3 t a/2 (t=1 the hopping, a=1 the bond
    length), so the lower band has Berry curvature -tau v^2/(2 m^2) and an
    isotropic metric g_xx = g_yy = v^2/(4 m^2), g_xy = 0, in Cartesian
    units (the valley-contrasting Berry curvature of Xiao, Yao and Niu,
    PRL 99, 236809 (2007)); the sign of the curvature alternates between
    the two valleys. H(K) is diagonal here, so both gauges agree at this
    one point, and this test pins the Cartesian scale rather than the
    gauge"""
    m, v = 0.3, 1.5
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(m)
    kr = [1/3., 1/3., 0.] if valley == 1 else [2/3., 2/3., 0.]
    g = h.geometry
    A = np.array([g.a1[:2], g.a2[:2]])
    K = 2*np.pi*np.linalg.solve(A, np.array(kr[:2])) # A K/(2 pi) = kr
    Q = _cartesian_qgt(h, K, [0])
    assert np.isclose(-2*Q[0, 1].imag, -valley*v**2/(2*m**2))
    assert np.allclose(Q.real, v**2/(4*m**2)*np.eye(2))


def test_qgt_matches_analytic_two_band_formula_in_both_gauges():
    """Independent analytic benchmark, computed without using any of this
    module's code: for a two-band Bloch Hamiltonian H(k) = d0(k) I +
    d(k).sigma (exactly the spinless Haldane model here), the lower band's
    quantum metric and Berry curvature have the closed forms (see e.g.
    Xiao, Chang & Niu, Rev. Mod. Phys. 82, 1959 (2010), Sec. II.B, mapping
    a two-level Hamiltonian to a spin in an effective field d(k))

      g_ij  =  (1/4) (d_i-hat) . (d_j-hat)
      Omega_xy = (1/2) d_hat . (d_x-hat x d_y-hat)

    with d_hat = d/|d|. This pins the *absolute scale* of the quantum
    metric (unlike the Chern-number and geometric-bound checks above,
    which are both invariant under an overall rescaling Q -> lambda^2 Q,
    so neither would catch e.g. a missing/duplicated prefactor). d(k) is
    read off the Bloch Hamiltonian of each gauge, built here from
    h.get_hk_gen() and the orbital positions, and differentiated with a
    plain central finite difference, entirely independent of qgt.py's
    exact analytic multicell derivative."""
    h = _haldane_model(t2=0.2)
    dk = 1e-5
    pauli = [np.array([[0, 1], [1, 0]], dtype=complex),
             np.array([[0, -1j], [1j, 0]], dtype=complex),
             np.array([[1, 0], [0, -1]], dtype=complex)]
    for gauge in ["atomic", "lattice"]:
        hk = _bloch_generator(h, gauge)
        def dhat(k):
            d = np.array([np.real(np.trace(hk(k)@s))/2. for s in pauli])
            return d/np.linalg.norm(d)
        for k in ([0.1, 0.2, 0.], [0.31, 0.17, 0.], [0.05, 0.4, 0.]):
            k = np.array(k, dtype=float)
            ex, ey = np.array([1., 0., 0.]), np.array([0., 1., 0.])
            dx = (dhat(k+dk*ex) - dhat(k-dk*ex))/(2*dk)
            dy = (dhat(k+dk*ey) - dhat(k-dk*ey))/(2*dk)
            g_analytic = 0.25*np.array([[np.dot(dx, dx), np.dot(dx, dy)],
                                         [np.dot(dy, dx), np.dot(dy, dy)]])
            omega_analytic = 0.5*np.dot(dhat(k), np.cross(dx, dy))

            Q = topology.quantum_geometric_tensor(h, k=k, occ_idxs=[0],
                                                  gauge=gauge)
            g_num = topology.quantum_metric_from_qgt(Q).real
            omega_num = topology.berry_curvature_from_qgt(Q)[0, 1].real

            assert np.allclose(g_num, g_analytic, atol=1e-5)
            assert np.isclose(omega_num, omega_analytic, atol=1e-5)


def test_qgt_degenerate_subspace_without_gap_raises():
    """Selecting a subspace that is not gapped from its complement (e.g.
    only one of the two exactly spin-degenerate occupied bands) makes the
    sum-over-states denominator singular; this must fail loudly rather
    than silently return a wrong number."""
    h = _haldane_model(has_spin=True, t2=0.2)
    with pytest.raises(ValueError):
        topology.quantum_geometric_tensor(h, k=[0.31, 0.17, 0.], occ_idxs=[0])


def test_qgt_default_subspace_refuses_a_metal():
    """The Haldane model with t2=0.1 has its lower band between -1.05 and
    -0.25 on the mesh and the upper one above 0.65. A uniform onsite energy
    of 0.8 brings zero energy inside the lower band, a metal, so the bands
    below zero are not a subspace over the mesh and the default must
    refuse, although no two bands touch. The same band chosen by hand with
    occ_idxs keeps its Chern number, the one of the insulator at onsite
    energy 0.2, where the default works and gives C=1 like the Wilson
    loop. A single k-point never refuses: the flat band of the Lieb
    lattice sits at zero energy to rounding, and the default there is the
    lowest band alone."""
    def model(onsite):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
        h.add_haldane(0.1)
        h.add_onsite(onsite)
        return h
    metal = model(0.8)
    with pytest.raises(ValueError):
        topology.chern_from_qgt(metal, nk=20)
    insulator = model(0.2)
    c = topology.chern_from_qgt(insulator, nk=20)
    assert abs(c - 1.) < 1e-3
    assert abs(c - insulator.get_chern(nk=12)) < 1e-3
    assert abs(topology.chern_from_qgt(metal, nk=20, occ_idxs=[0]) - c) < 1e-10
    lieb = geometry.lieb_lattice().get_hamiltonian(has_spin=False)
    k = [0.1, 0.2, 0.]
    Q = topology.quantum_geometric_tensor(lieb, k=k)
    Q0 = topology.quantum_geometric_tensor(lieb, k=k, occ_idxs=[0])
    assert np.trace(Q0.real) > 1e-3 # a nonzero quantum metric
    assert np.max(np.abs(Q - Q0)) < 1e-12
