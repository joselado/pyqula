"""Physical invariants of the Kubo-Greenwood optical conductivity
(src/pyqula/conductivity.py).

The absolute normalization is pinned by two analytically known results --
the f-sum-rule weight 2|t|/pi of a half-filled nearest-neighbour chain and
the universal optical conductivity pi*e^2/(4h) of (spinless) graphene --
and the antisymmetric part is pinned against pyqula's own, independent
Fukui-Hatsugai-Suzuki Chern number.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import strain
from pyqula import conductivity
from pyqula import topology


def _chain():
    """Half-filled spinless nearest-neighbour chain, E(K) = 2 t cos(K)
    with t = 1 (pyqula's default hopping)"""
    return geometry.chain().get_hamiltonian(has_spin=False)


def _haldane(t2=0.2, has_spin=False):
    """Spinless Haldane model, a Chern insulator. As in
    tests/topology/test_quantum_geometric_tensor.py, the direct gap for
    t2=0.2 is [-0.9,0.9] at every k and shift_fermi(0.3) leaves a safe
    margin to either band edge everywhere in the Brillouin zone."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_haldane(t2)
    h.shift_fermi(0.3)
    return h


def test_chain_weights_match_the_analytic_value():
    """The two weights that fix the absolute normalization of the module.
    For a half-filled nearest-neighbour chain, E(K) = 2 t cos(K) with
    K = 2 pi k the Cartesian crystal momentum, the diamagnetic weight is

      W_xx = (1/2pi) int dK f(E) (-2 t cos K) = 2|t|/pi

    and, since a single band has no interband transitions, the whole f-sum
    rule weight sits in the Drude term, so D_xx = W_xx = 2|t|/pi as well.
    A missing (or spurious) factor of 2*pi in the k-derivative, or the use
    of a normalized rather than a true lattice vector, would show up here
    immediately.

    Both are evaluated at T=0.05, and the analytic value is the T -> 0 one,
    from which finite T pulls them away by a Sommerfeld correction of order
    T^2."""
    h = _chain()
    W = conductivity.sum_rule_weight(h, nk=200, T=0.05)
    D = conductivity.drude_weight(h, nk=200, T=0.05)
    analytic = 2./np.pi
    assert np.isclose(W[0,0], analytic, atol=2e-3)
    assert np.isclose(D[0,0], analytic, atol=2e-3)
    # the chain lies along x, so every other component vanishes
    assert np.max(np.abs(W[1:,:])) < 1e-12
    assert np.max(np.abs(D[1:,:])) < 1e-12


def test_chain_f_sum_rule():
    """int_{-inf}^{inf} Re sigma_xx(omega) domega = pi * W_xx, with W the
    diamagnetic weight computed independently from the second
    k-derivative of the Hamiltonian. This ties the spectrum (Drude peak
    included) to the normalization checked above. The window is finite, so
    the Lorentzian tails cost a fraction of a percent."""
    h = _chain()
    ws = np.linspace(-40., 40., 4001)
    ws, sigma = conductivity.optical_conductivity(h, energies=ws, nk=200,
            T=0.05, delta=0.2)
    weight = np.trapezoid(sigma[:,0,0].real, ws)/np.pi
    W = conductivity.sum_rule_weight(h, nk=200, T=0.05)[0,0]
    assert np.isclose(weight, W, rtol=2e-2)
    assert np.isclose(weight, 2./np.pi, rtol=2e-2)


def test_graphene_universal_optical_conductivity():
    """Pristine graphene has a universal interband conductivity
    sigma = pi e^2/(2 h) once the two spins are counted, i.e.
    pi e^2/(4 h) = 1/8 in the e^2/hbar units used here for the spinless
    model, flat over the frequency window where the dispersion is Dirac
    like. This is a purely interband, absolute-scale check in 2D -- it is
    what catches a velocity operator that misses the intracell bonds."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    ws, sigma = conductivity.optical_conductivity(h,
            energies=[0.2,0.4], nk=120, T=0.01, delta=0.04)
    universal = np.pi/(4.*2.*np.pi) # pi e^2/(4 h), in e^2/hbar
    assert np.allclose(sigma[:,0,0].real, universal, rtol=0.1)
    assert np.allclose(sigma[:,1,1].real, universal, rtol=0.1)


def test_hall_conductivity_of_a_chern_insulator(tmp_path, monkeypatch):
    """The DC limit of the antisymmetric part of a Chern insulator is
    quantized, sigma_xy(omega->0) = -C e^2/h = -C/(2 pi) in the units of
    this module (see conductivity.py for that sign convention). C is taken
    from pyqula's independent Fukui-Hatsugai-Suzuki implementation, and
    both signs of the Haldane flux are checked so that the test really
    constrains the sign and not just the magnitude. sigma_xx must vanish
    at the same time -- a Chern insulator is gapped."""
    monkeypatch.chdir(tmp_path) # topology.chern writes *.OUT files to cwd
    for t2 in [0.2, -0.2]:
        h = _haldane(t2=t2)
        c = topology.chern(h, nk=20)
        assert abs(round(c)-c) < 1e-6 and round(c) != 0
        ws, sigma = conductivity.optical_conductivity(h, energies=[0.],
                nk=30, T=0.01, delta=1e-3)
        assert np.isclose(2.*np.pi*sigma[0,0,1].real, -round(c), atol=1e-3)
        assert abs(sigma[0,0,1].imag) < 1e-6
        assert abs(sigma[0,0,0]) < 1e-3


def test_drude_weight_separates_metals_from_insulators():
    """The Drude weight vanishes in a gapped system and is positive in a
    metal, and switching the intraband channel off removes exactly that
    contribution from sigma(omega->0)."""
    metal = _chain()
    insulator = _haldane()
    assert conductivity.drude_weight(metal, nk=200, T=0.05)[0,0] > 0.5
    assert abs(conductivity.drude_weight(insulator, nk=24, T=0.02)[0,0]) < 1e-6
    # the metal's zero-frequency conductivity is the Drude peak, D/delta
    delta = 0.05
    ws, sigma = conductivity.optical_conductivity(metal, energies=[0.],
            nk=200, T=0.05, delta=delta)
    D = conductivity.drude_weight(metal, nk=200, T=0.05)[0,0]
    assert np.isclose(sigma[0,0,0].real, D/delta, rtol=1e-2)
    ws, inter = conductivity.optical_conductivity(metal, energies=[0.],
            nk=200, T=0.05, delta=delta, intraband=False)
    assert abs(inter[0,0,0]) < 1e-10 # a single band has nothing interband


def test_unsupported_hamiltonians_raise():
    """Zero-dimensional Hamiltonians, and Nambu (superconducting) ones, are
    rejected rather than silently wrong (3D crystals are covered in
    test_optical_3d.py)."""
    g0 = geometry.chain().supercell(4)
    g0.dimensionality = 0
    h0 = g0.get_hamiltonian(has_spin=False)
    with pytest.raises(NotImplementedError, match="dimensionality 0"):
        conductivity.optical_conductivity(h0, energies=[1.], nk=4)
    hsc = geometry.chain().get_hamiltonian(has_spin=True)
    hsc.add_swave(0.2)
    with pytest.raises(NotImplementedError):
        conductivity.optical_conductivity(hsc, energies=[1.], nk=4)


def test_drude_weight_does_not_depend_on_the_cell():
    """At the default mesh and temperature the Drude weight of a doped chain
    is the same with one and with two sites per cell, and it is the whole
    sum-rule weight. The analytic value at T=0 is
    (2/pi) sqrt(1-(mu/2)^2), and the Sommerfeld correction at the default
    T=0.05 is of order T^2"""
    mu = 0.37
    Ds = []
    for g in [geometry.chain(), geometry.chain().get_supercell(2)]:
        h = g.get_hamiltonian(has_spin=False)
        h.add_onsite(mu)
        Ds.append(h.get_drude_weight()[0,0])
        assert np.isclose(h.get_sum_rule_weight()[0,0], Ds[-1], rtol=1e-3)
    assert np.isclose(Ds[0], Ds[1], rtol=1e-3)
    assert np.isclose(Ds[0], 2./np.pi*np.sqrt(1.-(mu/2.)**2), rtol=5e-3)


@pytest.mark.parametrize("gap,exact", [(0., 2./np.pi), (0.2, 0.)])
def test_drude_weight_of_a_half_filled_chain_with_two_sites(gap, exact):
    """At low temperature, and on a mesh coarser than the gap, a staggered
    potential makes the chain an insulator with no Drude weight. Without it
    the two bands touch at the Fermi level, and the chain is a metal"""
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: gap/2. if r[0]<np.mean(g.r[:,0]) else -gap/2.)
    assert abs(h.get_drude_weight(nk=20, T=0.002)[0,0] - exact) < 5e-3


def test_drude_weight_is_the_fermi_surface_sum():
    """The Drude weight comes from the sum rule, W minus the interband
    weight. On a mesh that resolves the temperature it has to be the average
    of -df/dE v^a v^b over the Fermi surface, which sigma^intra(0) = D/delta
    sums directly. A Kane-Mele crystal without C3 has degenerate bands,
    spin-orbit coupling, a nonorthogonal cell and a finite D_xy"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.05)
    strain.uniaxial_strain(h, d=[1.,1.,0.], s=0.4)
    h.add_onsite(1.)
    kw = dict(nk=60, T=0.2)
    D = h.get_drude_weight(**kw)
    s = h.get_optical_conductivity(energies=[0.], delta=0.1,
            interband=False, **kw)[1][0].real
    assert abs(D[0,1]) > 1e-2 # the off-diagonal part is really tested
    assert np.max(np.abs(D-s*0.1)) < 1e-6*np.max(np.abs(D))


def test_drude_peak_of_a_chain_at_the_defaults():
    """The zero-frequency conductivity of a one-band metal is W/delta, with
    W the sum-rule weight at the same temperature"""
    h = _chain()
    h.add_onsite(0.2)
    s = h.get_optical_conductivity(energies=[0.])[1][0,0,0].real
    W = h.get_sum_rule_weight(nk=400, T=0.1)[0,0] # T = delta = 0.1
    assert np.isclose(s*0.1, W, rtol=1e-3)


def test_drude_peak_of_a_metal_at_the_default_mesh():
    """The dc conductivity of a metal is the Drude weight over delta. The
    Fermi surface at T = 0.1 is narrower than the spacing of the default
    mesh, so its weight has to come from the sum rule. The oracle is the sum
    over the Fermi surface on a mesh fine enough for it"""
    T = delta = 0.1
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    h.shift_fermi(-2.)
    s = conductivity.optical_conductivity(h, energies=[0.], T=T,
            delta=delta)[1][0]
    g = h.geometry
    a = np.array([g.a1, g.a2, g.a1+g.a2])[:,0:2] # the three hoppings
    assert np.allclose(np.linalg.norm(a, axis=1), 1.)
    x = 2*np.pi*np.arange(400)/400
    p1, p2 = np.meshgrid(x, x) # K.a1 and K.a2
    p = np.array([p1.ravel(), p2.ravel(), (p1+p2).ravel()])
    e = 2*np.sum(np.cos(p), axis=0) - 2.
    v = -2*a.T@np.sin(p) # dE/dK
    df = 1./(4*T*np.cosh(e/(2*T))**2) # -df/dE
    area = abs(np.linalg.det(a[0:2]))
    drude = (v*df)@v.T/p.shape[1]/area
    assert np.max(np.abs(s[0:2,0:2]-drude/delta)) < 1e-2*drude[0,0]/delta


def test_undoped_graphene_at_zero_temperature_at_the_default_mesh():
    """The Dirac point is not a point of the default mesh, so at T = 0 the
    conductivity has to be the universal 1/8"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    kw = dict(energies=[0.], T=0., delta=0.1, component="xx")
    s = conductivity.optical_conductivity(h, **kw)[1][0].real
    assert abs(s-1./8.) < 5e-3


def test_drude_peak_of_a_band_window_at_zero_temperature_is_reported():
    """With a band window the Drude weight is a sum over a Fermi surface of
    width T, and at T = 0 a metal would lose its peak in silence"""
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    with pytest.warns(UserWarning, match="T=0"):
        conductivity.optical_conductivity(h, energies=[0.], nk=10, T=0.,
                ewindow=[-10.,10.])
