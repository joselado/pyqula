"""Linear spin waves with exchange tensors (spinwavestk/lsw.py), the Chern
number of their bands and the magnon thermal Hall conductivity
(spinwavestk/topology.py, topologytk/thermalhall.py).

The benchmark is the Kitaev-Heisenberg model in a [111] field of McClarty
et al. (arXiv:1802.04283): H = J sum S_i.S_j + 2K sum S_i^g S_j^g - h.S,
with the 4x4 spin-wave matrix of their supplement written out below, their
Chern numbers +-1 at the Kitaev point for h/S > 4, the touching of the two
bands at K when K=0, and their high-field effective two-band model, whose
thermal Hall conductivity the full Bogoliubov problem approaches as h
grows. Their bond vectors delta_g are written in plane coordinates in
which the cubic [111] axis points along -z: with the cubic axes
right-handed and [111] along -z, our M(k) is theirs up to the phase of the
bosons a -> exp(-i pi/6) a (with [111] along +z it is the complex
conjugate at -k, the mirror image, whose Chern numbers are the opposite).
"""

import numpy as np
import pytest
from scipy.integrate import quad

from pyqula import geometry
from pyqula import spinwaves
from pyqula.topologytk import thermalhall

S3 = np.sqrt(3.)
# the A -> B bonds of geometry.honeycomb_lattice(), labeled by the cubic
# component of the Kitaev coupling; McClarty's delta_g rotated by -90
# degrees, the rotation that takes their lattice to pyqula's
BONDS = {"x": np.array([1., 0., 0.]), "y": np.array([-.5, S3/2, 0.]),
         "z": np.array([-.5, -S3/2, 0.])}


def cubic_axes():
    """Right-handed cubic axes with [111] along -z, each one perpendicular
    in the plane to the bond of its own Kitaev component"""
    out = {}
    angle = {"x": 0., "y": 120., "z": 240.}
    for k, a in angle.items():
        th = np.deg2rad(a-90.)
        p = np.array([np.cos(th), np.sin(th), 0.])
        out[k] = np.sqrt(2./3.)*p - np.array([0., 0., 1.])/S3
    return out


def kitaev_heisenberg(J, K, h, S=0.5, field_sign=1., g=None):
    """The spin model of McClarty et al. in a field h along [111] (times
    field_sign)"""
    if g is None: g = geometry.honeycomb_lattice()
    e = cubic_axes()
    def fun(r1, r2):
        d = np.array(r2)-np.array(r1)
        for k, b in BONDS.items():
            if np.linalg.norm(d-b) < 1e-6 or np.linalg.norm(d+b) < 1e-6:
                return J*np.identity(3) + 2.*K*np.outer(e[k], e[k])
        return 0.
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(len(g.r))
    sm.add_exchange(fun, rcut=1.1)
    sm.add_field(field_sign*h*(-np.array([0., 0., 1.]))) # [111] is -z
    return sm


def mcclarty_matrix(J, K, h, S, k):
    """The spin-wave matrix of the supplement of arXiv:1802.04283 at the
    cartesian momentum k of their lattice"""
    dx, dy, dz = np.array([0., 1.]), np.array([-S3/2, -.5]), \
            np.array([S3/2, -.5])
    w = 2.*np.pi/3.
    def s(sign, p): # sum over the bonds with the phases p
        return sum(np.exp(sign*1j*(k@d) + 1j*q) for d, q in zip((dx, dy, dz),
                   p))
    diag = -3*J*S - 2*K*S + h
    c = (J + 2*K/3.)*S
    A = np.array([[diag, c*s(1, (0, 0, 0))], [c*s(-1, (0, 0, 0)), diag]])
    Amk = np.array([[diag, c*s(-1, (0, 0, 0))], [c*s(1, (0, 0, 0)), diag]])
    B = np.array([[0., 2*K*S/3.*s(1, (w, -w, 0))],
                  [2*K*S/3.*s(-1, (w, -w, 0)), 0.]])
    return np.block([[A, B], [np.conj(B).T, Amk.T]])


def cartesian(g, q):
    """The cartesian momentum of the reduced one"""
    return 2.*np.pi*(q[0]*np.array(g.b1) + q[1]*np.array(g.b2))[0:2]


R90 = np.array([[0., -1.], [1., 0.]]) # pyqula's lattice to McClarty's


def test_the_spin_wave_matrix_is_the_one_of_mcclarty():
    J, K, S = np.cos(0.3), np.sin(0.3), 0.5
    for h in [3., 5.]:
        sm = kitaev_heisenberg(J, K, h, S)
        sw = sm.get_spinwave_hamiltonian()
        p = np.exp(-1j*np.pi/6.)
        U = np.diag([p, p, np.conj(p), np.conj(p)])
        for q in [[0.13, 0.29, 0.], [0.41, 0.07, 0.], [1/3., 1/3., 0.]]:
            M = sw.hk_atomic(q)
            Mc = mcclarty_matrix(J, K, h, S, R90@cartesian(sm.geometry, q))
            assert np.max(np.abs(M - np.conj(U).T@Mc@U)) < 1e-13
            # and the energies are the positive eigenvalues of sigma_3 M
            e = np.sort(np.linalg.eigvals(np.diag([1, 1, -1, -1])@Mc).real)
            assert np.max(np.abs(sw.energies(q) - e[2:])) < 1e-12
            # the cell convention is the same matrix up to a diagonal phase
            assert np.max(np.abs(np.linalg.eigvalsh(sw.hk(q))
                - np.linalg.eigvalsh(M))) < 1e-12


@pytest.mark.parametrize("hS", [4.5, 6., 10.])
def test_the_kitaev_point_has_chern_bands(hS):
    """C = -1 and +1 for the lower and upper band at theta = pi/2 for every
    h/S above the threshold 4 (McClarty et al.: +-1 for h/S >= 4)"""
    S = 0.5
    sm = kitaev_heisenberg(0., 1., hS*S, S)
    for nq in [12, 18]:
        c0 = sm.get_magnon_chern(bands=[0], nq=nq)
        c1 = sm.get_magnon_chern(bands=[1], nq=nq)
        assert abs(c0 + 1.) < 1e-9 and abs(c1 - 1.) < 1e-9
    assert abs(sm.get_magnon_chern(bands=[0, 1], nq=12)) < 1e-9


def test_the_bands_touch_at_K_without_the_kitaev_coupling():
    S = 0.5
    sm = kitaev_heisenberg(1., 0., 8.*S, S)
    kp = [1/3., 1/3., 0.] # the K point of this cell
    e = sm.get_magnon_energies(kp)
    assert abs(e[1]-e[0]) < 1e-10
    with pytest.raises(ValueError, match="degenerate"):
        sm.get_magnon_chern(bands=[0], nq=12) # a mesh that holds K
    # and the Kitaev coupling opens the gap there
    e = kitaev_heisenberg(np.cos(0.3), np.sin(0.3), 8.*S, S
            ).get_magnon_energies(kp)
    assert e[1]-e[0] > 0.01


def test_a_goldstone_mode_is_refused():
    """A Heisenberg ferromagnet with no field has a zero mode at Gamma"""
    g = geometry.honeycomb_lattice()
    sm = spinwaves.SpinModel(g)
    sm.add_exchange(lambda r1, r2: -1.*(abs(np.linalg.norm(
        np.array(r1)-np.array(r2))-1.) < 1e-6), rcut=1.1)
    with pytest.raises(ValueError, match="not positive definite"):
        sm.get_magnon_energies([0., 0., 0.], directions=[0., 0., 1.])
    # a small field gaps it
    sm.add_field([0., 0., 0.01])
    assert abs(sm.get_magnon_energies([0., 0., 0.])[0] - 0.01) < 1e-12


def test_a_reference_that_is_not_stationary_is_refused():
    """With a Kitaev coupling the polarized state is stationary along
    [111] but not along a generic direction"""
    sm = kitaev_heisenberg(0., 1., 3.)
    with pytest.raises(ValueError, match="not a classical stationary"):
        sm.get_spinwave_hamiltonian(directions=[0.3, 0.1, 1.])


def test_the_neel_state_with_a_local_frame_per_site():
    """An XXZ honeycomb antiferromagnet, Neel along z with spins down on
    one sublattice and a field h along z: E(k) = S sqrt((3 Jz)^2 -
    (Jxy |gamma_k|)^2) -+ h, gamma_k the sum over the three bonds"""
    g = geometry.honeycomb_lattice()
    Jxy, Jz, h, S = 1., 1.4, 0.13, 1.5
    def fun(r1, r2):
        if abs(np.linalg.norm(np.array(r1)-np.array(r2))-1.) < 1e-6:
            return np.diag([Jxy, Jxy, Jz])
        return 0.
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(2)
    sm.add_exchange(fun, rcut=1.1)
    sm.add_field([0., 0., h])
    nd = [[0., 0., 1.], [0., 0., -1.]]
    for q in [[0.13, 0.29, 0.], [0.41, 0.07, 0.], [0., 0., 0.]]:
        k = cartesian(g, q)
        gk = sum(np.exp(1j*k@b[0:2]) for b in BONDS.values())
        w = S*np.sqrt((3*Jz)**2 - (Jxy*abs(gk))**2)
        e = sm.get_magnon_energies(q, directions=nd)
        assert np.max(np.abs(e - np.array([w-h, w+h]))) < 1e-12


def dm_ferromagnet(J=-1., D=0.2, h=0.5, S=1., g=None, bonds=(1., 1., 1.)):
    """A honeycomb ferromagnet with a second-neighbour
    Dzyaloshinskii-Moriya vector D nu_ij z, nu_ij = +-1 the chirality of
    the path i -> l -> j through the common neighbour l; bonds scales J on
    the three first-neighbour bonds"""
    if g is None: g = geometry.honeycomb_lattice()
    def fun(r1, r2):
        d = np.array(r2)-np.array(r1)
        dist = np.linalg.norm(d)
        for w, b in zip(bonds, BONDS.values()):
            if min(np.linalg.norm(d-b), np.linalg.norm(d+b)) < 1e-6:
                return w*J
        if abs(dist-S3) < 1e-6: return dm_tensor(D*nu(r1, r2))
        return 0.
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(len(g.r))
    sm.add_exchange(fun, rcut=1.8)
    sm.add_field([0., 0., h])
    return sm


def dm_tensor(Dz):
    """The tensor of Dz (S_i x S_j)_z"""
    m = np.zeros((3, 3))
    m[0, 1], m[1, 0] = Dz, -Dz
    return m


def nu(r1, r2):
    """The chirality of the second-neighbour path r1 -> l -> r2 through
    the common neighbour l, on the honeycomb lattice of unit bond length,
    whose bonds go along +BONDS from the sublattice of (-0.5, 0) and along
    -BONDS from the other one"""
    a = np.array([[1.5, -1.5], [S3/2, S3/2]])
    x = np.linalg.solve(a, (np.array(r1)-np.array([-.5, 0., 0.]))[0:2])
    s = 1. if np.max(np.abs(x-np.round(x))) < 1e-6 else -1.
    d = np.array(r2)-np.array(r1)
    for b in BONDS.values():
        l = s*b
        if abs(np.linalg.norm(d-l)-1.) < 1e-6:
            return float(np.sign(np.cross(l, d-l)[2]))
    raise ValueError("not a second neighbour")


def independent_dm_kappa(J, D, h, S, T, nq, g):
    """kappa_xy of the honeycomb DM ferromagnet from A(k) alone, written
    with S^+ = sqrt(2S) a: the pair term D nu (S_i x S_j)_z is
    i D S nu (a_j^dag a_i - a_i^dag a_j), so A(k) has 2 D S sum sin(k.d)
    on the diagonal, with the opposite sign on the two sublattices, and
    J S gamma_k off the diagonal; the standard Berry curvature of its
    eigenvectors in the velocity form, and c_2 in its closed form"""
    from scipy.special import spence
    r = np.array(g.r)
    # second-neighbour vectors of the site 0 with nu = +1
    nnn = []
    for a1 in range(-2, 3):
        for a2 in range(-2, 3):
            d = a1*np.array(g.a1) + a2*np.array(g.a2)
            if abs(np.linalg.norm(d)-S3) < 1e-6 and nu(r[0], r[0]+d) > 0:
                nnn.append(d[0:2])
    bonds = [b[0:2] for b in BONDS.values()]
    def A(k):
        m = 2.*D*S*sum(np.sin(k@d) for d in nnn)
        gk = J*S*sum(np.exp(1j*k@b) for b in bonds)
        return np.array([[h-3*J*S+m, gk], [np.conj(gk), h-3*J*S-m]])
    def dA(k, u):
        m = 2.*D*S*sum(np.cos(k@d)*(u@d) for d in nnn)
        gk = J*S*sum(1j*(u@b)*np.exp(1j*k@b) for b in bonds)
        return np.array([[m, gk], [np.conj(gk), -m]])
    def c2(rho):
        return ((1+rho)*np.log((1+rho)/rho)**2 - np.log(rho)**2
                - 2.*spence(1.+rho))
    b1, b2 = np.array(g.b1[0:2]), np.array(g.b2[0:2])
    area = (2*np.pi)**2*abs(b1[0]*b2[1]-b1[1]*b2[0])
    out = 0.
    for i in range(nq):
        for j in range(nq):
            k = 2*np.pi*((i+0.5)/nq*b1 + (j+0.5)/nq*b2)
            e, v = np.linalg.eigh(A(k))
            vx = np.conj(v.T)@dA(k, np.array([1., 0.]))@v
            vy = np.conj(v.T)@dA(k, np.array([0., 1.]))@v
            for n in range(2):
                om = -2*np.imag(vx[n, 1-n]*vy[1-n, n])/(e[n]-e[1-n])**2
                out += c2(1./np.expm1(e[n]/T))*om
    return -T*out*area/nq**2/(4*np.pi**2)


def test_the_number_conserving_limit_against_a_from_a_alone():
    J, D, h, S, T = -1., 0.2, 0.5, 1., 0.7
    g = geometry.honeycomb_lattice()
    sm = dm_ferromagnet(J, D, h, S, g)
    sw = sm.get_spinwave_hamiltonian()
    assert max(np.max(np.abs(b)) for b in sw.beta) == 0. # no B block
    k1 = sm.get_magnon_thermal_hall(T=T, nq=24, method="derivative",
            shift=(0.5/24, 0.5/24))
    k2 = independent_dm_kappa(J, D, h, S, T, 24, g)
    assert abs(k1 - k2) < 1e-10*abs(k2)
    assert abs(k2) > 1e-3
    # the Chern numbers are those of the Haldane model, +-1
    c = [sm.get_magnon_chern(bands=[n], nq=12) for n in (0, 1)]
    assert abs(abs(c[0]) - 1.) < 1e-9 and abs(c[0] + c[1]) < 1e-9


def test_the_two_methods_agree_and_the_plaquettes_converge():
    sm = kitaev_heisenberg(0., 1., 3.)
    T = [0.3, 1., 3.]
    ref = sm.get_magnon_thermal_hall(T=T, nq=24, method="derivative")
    # the derivative form has converged at nq=24
    k36 = sm.get_magnon_thermal_hall(T=T, nq=36, method="derivative")
    assert np.max(np.abs(k36-ref)) < 1e-4*np.max(np.abs(ref))
    errs = []
    for nq in [12, 24, 48]:
        k = sm.get_magnon_thermal_hall(T=T, nq=nq, method="plaquette")
        errs.append(np.max(np.abs(k-ref))/np.max(np.abs(ref)))
    # second order in the mesh: a factor of about 4 per doubling
    assert errs[2] < 0.01
    assert 3. < errs[0]/errs[1] < 5. and 3. < errs[1]/errs[2] < 5.


def test_kappa_changes_sign_with_the_field():
    """kappa_xy is odd under time reversal, which reverses the field and
    the moments: exactly opposite, at every temperature"""
    T = [0.5, 1.]
    for J, K in [(0., 1.), (np.cos(0.3), np.sin(0.3))]:
        k1 = kitaev_heisenberg(J, K, 4.).get_magnon_thermal_hall(T=T, nq=12)
        k2 = kitaev_heisenberg(J, K, 4., field_sign=-1.
                ).get_magnon_thermal_hall(T=T, nq=12)
        assert np.max(np.abs(k1+k2)) < 1e-12*np.max(np.abs(k1))
        assert np.min(np.abs(k1)) > 1e-4*np.max(np.abs(k1))


def test_kappa_does_not_depend_on_the_cell():
    """Moving a site by a lattice vector, or taking the lattice vectors
    in the other order (a left-handed cell), changes nothing"""
    T = [0.5, 2.]
    for build in (lambda g: kitaev_heisenberg(0., 1., 3., g=g),
                  lambda g: dm_ferromagnet(g=g),
                  lambda g: dm_ferromagnet(g=g, bonds=(1., 0.7, 0.4))):
        g = geometry.honeycomb_lattice()
        ref = build(g).get_magnon_thermal_hall(T=T, nq=12)
        g1 = geometry.honeycomb_lattice()
        g1.r[1] = g1.r[1] + g1.a1 - 2*g1.a2
        g1.r2xyz()
        assert np.max(np.abs(build(g1).get_magnon_thermal_hall(T=T, nq=12)
            - ref)) < 1e-10*np.max(np.abs(ref))
        g2 = geometry.honeycomb_lattice()
        g2.a1, g2.a2 = g.a2.copy(), g.a1.copy()
        g2.update_reciprocal()
        assert np.max(np.abs(build(g2).get_magnon_thermal_hall(T=T, nq=12)
            - ref)) < 1e-10*np.max(np.abs(ref))


def _cell_kappa(sm, nq, T):
    """kappa_xy with the Bloch states of the cell convention, every site at
    the origin of its cell"""
    from pyqula.spinwavestk import topology
    sw = sm.get_spinwave_hamiltonian()
    m = topology.SpinWaveMesh(sw, nq, (0., 0.))
    f = np.array([m.fluxes([n], None)[0] for n in range(sw.n)])
    return thermalhall.kappa_from_fluxes(f, np.moveaxis(m.energies, 2, 0), T,
            sign=1.)


def test_the_cell_convention_is_not_kappa():
    """The cell convention differs from the atomic one by the curl of the
    mean position of the magnon. Weighted by c_2(E) it integrates to a
    vector that a rotation axis through a site sends to itself, so on the
    symmetric honeycomb lattice the two agree as the mesh is refined
    (measured on the DM ferromagnet: 1.05 %, 0.28 %, 0.07 % at nq = 12,
    24, 48, as 1/nq^2). With three different bonds no site has an axis,
    and the cell convention misses kappa_xy by 14 %, 15.9 %, 16.6 %"""
    T = [0.5, 2.]
    sym, asym = [], []
    for nq in (12, 24, 48):
        for out, bonds in ((sym, (1., 1., 1.)), (asym, (1., 0.7, 0.4))):
            sm = dm_ferromagnet(bonds=bonds)
            k = sm.get_magnon_thermal_hall(T=T, nq=nq)
            out.append(np.max(np.abs(_cell_kappa(sm, nq, T) - k))
                       / np.max(np.abs(k)))
    assert sym[0] > sym[1] > sym[2] and sym[2] < 0.005
    assert min(asym) > 0.1


def test_c2():
    """c_2(rho) = int_0^rho ln^2(1+1/t) dt, at rho = 1/(e^x-1)"""
    for x in [1e-3, 0.1, 1., 5., 20.]:
        rho = 1./np.expm1(x)
        # t = rho s, with the logarithmic singularity at s = 0
        ref = rho*quad(lambda s: np.log1p(1./(rho*s))**2, 0., 1.,
                       limit=200)[0]
        assert abs(thermalhall.c2(x) - ref) < 1e-9*ref
    assert abs(thermalhall.c2(0.) - np.pi**2/3.) < 1e-15
    # the low temperature tail, x^2 e^-x (1 + 2/x + 2/x^2 + ...)
    x = 60.
    assert abs(thermalhall.c2(x)/(np.exp(-x)*(x**2+2*x+2)) - 1.) < 1e-12
    # and the high temperature limit pi^2/3 - x
    x = 1e-4
    assert abs(thermalhall.c2(x) - (np.pi**2/3. - x)) < 1e-6


def test_the_high_temperature_saturation():
    """The Chern numbers of the positive bands add up to zero, so kappa/T
    vanishes as 1/T and kappa saturates at (1/4 pi^2) sum E flux"""
    sm = kitaev_heisenberg(0., 1., 3.)
    r = sm.get_magnon_thermal_hall(T=[1e3, 1e4], nq=24, method="derivative",
            full_output=True)
    sat = np.sum(r.energies*r.fluxes)/(4*np.pi**2)
    assert abs(np.sum(r.chern)) < 1e-10
    assert np.max(np.abs(r.kappa - sat)) < 1e-6*abs(sat)


@pytest.mark.slow
def test_the_high_field_limit_of_mcclarty():
    """kappa_xy of the full Bogoliubov problem against the effective
    two-band model of McClarty et al., A_eff = d_0 + d.sigma/2 with d_0
    and d of their supplement, whose curvature is i times their F^xy (their
    Eq. SFddd). The relative difference is of order 1/h; T = h/2"""
    S, J, K = 0.5, 0., 1.
    a = (3*J + 2*K)*S
    def gammas(k):
        dx, dy, dz = np.array([0., 1.]), np.array([-S3/2, -.5]), \
                np.array([S3/2, -.5])
        w = 2.*np.pi/3.
        e = lambda d, p: np.exp(-1j*(k@d) + 1j*p)
        return [(e(dx, px)+e(dy, py)+e(dz, 0.))/3. for px, py in
                [(0., 0.), (-w, w), (w, -w)]]
    def dvec(k, h):
        g0, g1, g2 = gammas(k)
        d0 = h - a - (K*S)**2/h*(abs(g1)**2 + abs(g2)**2)
        d = np.array([a*(np.conj(g0)+g0), 1j*a*(np.conj(g0)-g0),
                      -2*(K*S)**2/h*(abs(g1)**2 - abs(g2)**2)]).real
        return d0, d
    def kappa_eff(h, T, nq, g):
        tot = 0.
        b1, b2 = np.array(g.b1[0:2]), np.array(g.b2[0:2])
        area = (2*np.pi)**2*abs(b1[0]*b2[1]-b1[1]*b2[0])
        eps = 1e-6
        for i in range(nq):
            for j in range(nq):
                k = R90@(2*np.pi*(i/nq*b1 + j/nq*b2))
                d0, d = dvec(k, h)
                nd = np.linalg.norm(d)
                ddx = (dvec(k+[eps, 0.], h)[1]-dvec(k-[eps, 0.], h)[1])/(2*eps)
                ddy = (dvec(k+[0., eps], h)[1]-dvec(k-[0., eps], h)[1])/(2*eps)
                Fp = 0.5j*d@np.cross(ddy, ddx)/nd**3 # their F^xy_+
                for s in (1., -1.):
                    tot += thermalhall.c2((d0+s*nd/2.)/T)*s*(Fp/1j).real
        return -T*tot*area/nq**2/(4*np.pi**2)
    rel = []
    for hS, nq in [(6., 48), (12., 48), (24., 96)]:
        h = hS*S
        sm = kitaev_heisenberg(J, K, h, S)
        kf = sm.get_magnon_thermal_hall(T=h/2., nq=nq, method="derivative")
        ke = kappa_eff(h, h/2., nq, sm.geometry)
        rel.append(abs(kf-ke)/abs(kf))
    # 0.246, 0.122, 0.064: halved with every doubling of h
    assert rel[0] < 0.3 and rel[2] < 0.08
    assert 1.6 < rel[0]/rel[1] < 2.4 and 1.6 < rel[1]/rel[2] < 2.4
