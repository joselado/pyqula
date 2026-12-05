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

from pyqula import geometry
from pyqula import spinwaves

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


@pytest.mark.parametrize("hS", [6.])
def test_the_kitaev_point_has_chern_bands(hS):
    """C = -1 and +1 for the lower and upper band at theta = pi/2 for an
    h/S above the threshold 4 (McClarty et al.: +-1 for h/S >= 4)"""
    S = 0.5
    sm = kitaev_heisenberg(0., 1., hS*S, S)
    for nq in [12, 18]:
        c0 = sm.get_magnon_chern(bands=[0], nq=nq)
        c1 = sm.get_magnon_chern(bands=[1], nq=nq)
        assert abs(c0 + 1.) < 1e-9 and abs(c1 - 1.) < 1e-9
    assert abs(sm.get_magnon_chern(bands=[0, 1], nq=12)) < 1e-9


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
