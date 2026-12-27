"""The thermal Hall conductivity of the magnons of time-dependent
Hartree-Fock (bsetk/thermalhall.py), with the magnon put at the center of
its electron-hole pair, against the linear spin waves of the local
moments (spinwavestk) at strong coupling.

The magnet is the saturated honeycomb ferromagnet of the magnon Chern
tests (t' = 0.3, Kane-Mele 0.15, Zeeman 3, half filling), with the three
first-neighbour bonds made different, t = 1, 0.9, 0.8. On the symmetric
lattice every site has a threefold axis, and then the position of the
orbitals in the cell drops out of kappa_xy in the limit of a fine mesh
(the difference of two conventions is the curl of the mean position of
the mode, and the integral of the curl against c_2(E) is a vector that
the axis sends to itself, so zero). With different bonds no site has an
axis, and the cell convention of the lifted states misses kappa_xy of the
local moments by 6 % at every U, while the conventions with the orbitals
at their positions approach it as 1/U^2.

The spin model of the moments is the one of second order in the hopping
at half filling, for hoppings that conserve S_z: with t_s the coefficient
of c^dag_{i,s} c_{j,s}, the processes that hop an electron to j and back
give (2/U)[t_up conj(t_dn) S^+_i S^-_j + h.c.] + (2/U) sum_s |t_s|^2
n_{i,s} n_{j,s}, which is S_i^T J S_j with J_xx = J_yy = Re z, J_xy =
-J_yx = Im z for z = (4/U) t_up conj(t_dn), and J_zz = (2/U)(|t_up|^2 +
|t_dn|^2), with spins 1/2 in the field 2B of the electron Zeeman term B.
It is checked against the magnon energies before kappa_xy is compared:
their difference over the bandwidth falls as 1/U^2.
"""

import functools
from types import SimpleNamespace

import numpy as np

from pyqula import geometry
from pyqula import spinwaves
from pyqula.bsetk import thermalhall as bth
from pyqula.bsetk.spinflip import magnon_energies
from pyqula.topologytk import thermalhall

S3 = np.sqrt(3.)
BONDS = [np.array([1., 0., 0.]), np.array([-.5, S3/2, 0.]),
         np.array([-.5, -S3/2, 0.])]
SHIFT = (0.03, 0.07)
B = 3.


def _dense(m):
    return np.array(m.todense() if hasattr(m, "todense") else m)


def honeycomb(ts=(1., 0.9, 0.8), move=None, field=B):
    """The electrons, with the bonds ts and the second site moved by the
    lattice vector move (two integers)"""
    g = geometry.honeycomb_lattice()
    if move is not None:
        g.r[1] = g.r[1] + move[0]*g.a1 + move[1]*g.a2
        g.r2xyz()
    def f(r1, r2):
        d = np.array(r2)-np.array(r1)
        for t, b in zip(ts, BONDS):
            if min(np.linalg.norm(d-b), np.linalg.norm(d+b)) < 1e-6: return t
        if abs(np.linalg.norm(d)-S3) < 1e-6: return 0.3
        return 0.
    h = g.get_hamiltonian(fun=f)
    h.add_kane_mele(0.15)
    h.add_zeeman([0., 0., field])
    return h


@functools.lru_cache(maxsize=None)
def ferromagnet(U, move=None):
    h0 = honeycomb(move=move)
    h = h0.get_mean_field_hamiltonian(U=U, filling=0.5, mf="ferro", nk=6,
            tol=1e-10)
    return h0, h


def moments(h0, U):
    """The spin model of the moments of h0 at strong coupling (module
    docstring)"""
    g = h0.geometry
    hops = {tuple(int(x) for x in d): _dense(m)
            for d, m in h0.get_multicell().get_hopping_dict().items()}
    r = np.array(g.r)
    A = np.array([g.a1[0:2], g.a2[0:2]]).T
    def site(x): # the site and the cell of a position
        for i in range(len(r)):
            c = np.linalg.solve(A, (x-r[i])[0:2])
            if np.max(np.abs(c-np.round(c))) < 1e-6:
                return i, np.round(c).astype(int)
    def fun(r1, r2):
        i, c = site(np.array(r1))
        i2, c2 = site(np.array(r2))
        m = hops.get(tuple(int(x) for x in (c2[0]-c[0], c2[1]-c[1], 0)))
        if m is None: return 0.
        tu, td = m[2*i, 2*i2], m[2*i+1, 2*i2+1]
        z = (4./U)*tu*np.conj(td)
        J = np.zeros((3, 3))
        J[0, 0] = J[1, 1] = z.real
        J[0, 1], J[1, 0] = z.imag, -z.imag
        J[2, 2] = (2./U)*(abs(tu)**2 + abs(td)**2)
        return J
    sm = spinwaves.SpinModel(g)
    sm.spins = 0.5*np.ones(len(r))
    sm.add_exchange(fun, rcut=1.8)
    sm.add_field([0., 0., -2.*B]) # the moments point along -z
    return sm


def test_moving_an_orbital_by_a_lattice_vector():
    """kappa_xy does not change when a site of the cell is moved by a
    lattice vector, in every convention with the orbitals at their
    positions; the sign of the relative cell enters the hole and the
    center ones. The cell convention changes"""
    U, T = 8., [3., 6.]
    out = {}
    for move in (None, (1, 0), (1, -1)):
        h0, h = ferromagnet(U, move=move)
        r = bth.magnon_fluxes(h, bands=[0, 1], nq=8, shift=SHIFT, nk=6,
                conventions=("cell", "electron", "hole", "center"))
        sign = thermalhall.orientation(h.geometry)
        out[move] = {c: thermalhall.kappa_from_fluxes(r["fluxes"][c],
            r["energies"], T, sign=sign) for c in r["fluxes"]}
    ref = out[None]
    for move in ((1, 0), (1, -1)):
        for c in ("electron", "hole", "center"):
            assert np.max(np.abs(out[move][c] - ref[c])) < \
                    1e-8*np.max(np.abs(ref[c]))
        assert np.max(np.abs(out[move]["cell"] - ref["cell"])) > \
                0.05*np.max(np.abs(ref["cell"]))
    # the conventions differ by the electron-hole separation, which is
    # small but not zero at U=8
    assert 1e-6 < np.max(np.abs(ref["hole"]-ref["electron"])) < \
            0.05*np.max(np.abs(ref["center"]))


def test_the_strong_coupling_limit_is_the_spin_wave_of_the_moments():
    """kappa_xy of the TDHF magnons at the center of the pair against the
    linear spin waves of the moments, on the same mesh: 1.0072 at U=40 and
    1.00045 at U=160 (nq=12), while the cell convention stays at 0.94"""
    T = [3., 6.]
    dev, cell, err = [], [], []
    for U in (40., 160.):
        h0, h = ferromagnet(U)
        assert np.allclose(np.real(h.get_vev("sz")), -1., atol=1e-6)
        sm = moments(h0, U)
        sw = sm.get_spinwave_hamiltonian()
        rA = sm.get_magnon_thermal_hall(T=T, nq=12, shift=SHIFT,
                method="plaquette", full_output=True)
        bw = np.max(rA.energies) - np.min(rA.energies)
        e = max(np.max(np.abs(np.sort(magnon_energies(h, q=Q, nk=6).real)
            [0:2] - sw.energies(Q))) for Q in ([0.21, 0.37, 0.],
            [0.5, 0., 0.], [1/3., 1/3., 0.], [0., 0., 0.]))
        err.append(e/bw)
        r = bth.magnon_fluxes(h, bands=[0, 1], nq=12, shift=SHIFT, nk=6,
                conventions=("cell", "center"))
        assert r["edge"]["center"] < 1e-7 # bound inside the relative cell
        sign = thermalhall.orientation(h.geometry)
        kc = thermalhall.kappa_from_fluxes(r["fluxes"]["center"],
                r["energies"], T, sign=sign)
        kcell = thermalhall.kappa_from_fluxes(r["fluxes"]["cell"],
                r["energies"], T, sign=sign)
        assert np.max(np.abs(np.sum(r["fluxes"]["center"], axis=(1, 2))
            /(2*np.pi) - rA.chern)) < 1e-8 # C = +1, -1 in both
        dev.append(np.max(np.abs(kc/rA.kappa - 1.)))
        cell.append(np.max(np.abs(kcell/rA.kappa - 1.)))
        # and the method is the center convention
        assert np.max(np.abs(h.get_magnon_thermal_hall(T=T, bands=[0, 1],
            nq=12, shift=SHIFT, nk=6) - kc)) < 1e-14
    # the spin model is the limit, at order 1/U^2 in the energies
    assert err[0] < 0.005 and 12. < err[0]/err[1] < 20.
    # kappa_xy of the center convention approaches it as 1/U^2
    assert dev[0] < 0.01 and dev[1] < 1e-3 and 12. < dev[0]/dev[1] < 20.
    # the cell convention does not
    assert min(cell) > 0.05


def _antiferromagnet(ts, U, ms, field):
    """The Neel state with the staggered field ms: the free electrons and
    the mean field"""
    h0 = honeycomb(ts=ts, field=field)
    h0.add_antiferromagnetism(ms)
    return h0, h0.get_mean_field_hamiltonian(U=U, filling=0.5,
            mf="antiferro", nk=6, tol=1e-11)


def test_an_antiferromagnet_has_a_magnon_in_each_spin_flip_channel():
    """kappa_xy is the sum over the two magnons of an antiferromagnet, which
    carry opposite spin. On the symmetric honeycomb lattice inversion times
    time reversal is a symmetry, so the two cancel. With three different
    bonds and a uniform field they do not, and the sum is the one of the two
    spin waves of the moments, 2 % off at U=40, where one channel alone is
    26 times larger"""
    T = [0.3, 1., 3.]
    h0, h = _antiferromagnet((1., 1., 1.), 8., 0.5, 0.)
    one = h.get_magnon_thermal_hall(T=T, nq=6, channel="acoustic")
    assert np.min(np.abs(one)) > 1e-6
    r = h.get_magnon_thermal_hall(T=T, nq=6, full_output=True)
    assert np.max(np.abs(r.kappa)) < 1e-8*np.min(np.abs(one))
    assert r.channels == ["acoustic", "exchange"]
    U, T = 40., [0.2, 1., 3.]
    h0, h = _antiferromagnet((1., 0.9, 0.8), U, 0.05, 0.03)
    sm = moments(h0, U)
    m = np.real(np.diag(_dense(h0.intra)))
    sm.field = np.array([[0., 0., m[2*i+1]-m[2*i]] for i in range(2)])
    ref = sm.get_magnon_thermal_hall(T=T, nq=8, method="plaquette",
            directions=[[0., 0., np.sign(s)] for s in h.get_vev("sz")])
    k = h.get_magnon_thermal_hall(T=T, nq=8)
    assert np.max(np.abs(k/ref - 1.)) < 0.05


def test_a_channel_with_no_bound_magnon_adds_nothing():
    """A repulsive site binds the electron and the hole of its spin flip,
    and an attractive one pushes the pair into the Stoner continuum. So a
    Neel state with U=6 on one sublattice and U=-1 on the other has a bound
    magnon in one spin-flip channel only, and kappa_xy is the part of that
    channel"""
    h = honeycomb(ts=(1., 1., 1.), field=0.)
    r = np.array(h.geometry.r)
    def U(x): return [6., -1.][np.argmin(np.linalg.norm(r-x, axis=1))]
    h.add_antiferromagnetism(3.)
    h.add_onsite(lambda x: -U(x)/2.) # half filling on every site
    h = h.get_mean_field_hamiltonian(U=U, filling=0.5, mf="antiferro",
            nk=6, tol=1e-10)
    kw = dict(T=[1., 3.], nq=4, shift=SHIFT)
    out = h.get_magnon_thermal_hall(full_output=True, **kw)
    assert out.channels == ["exchange"] and out.bound > 1.
    one = h.get_magnon_thermal_hall(channel="exchange", **kw)
    assert np.max(np.abs(out.kappa/one - 1.)) < 1e-6


def test_the_cell_of_a_pair_is_the_shortest_one_on_an_elongated_mesh():
    """The separation of the electron and the hole on the 2x24 torus of the
    honeycomb lattice, against every image up to 40 cells away"""
    g = geometry.honeycomb_lattice()
    nks = np.array([2, 24])
    x = np.array([[0., 0.], [1/3, 1/3]])
    a = np.array([g.a1, g.a2])
    k = np.array([[i/2, j/24, 0.] for i in range(2) for j in range(24)])
    p = bth.PairCells(SimpleNamespace(kpoints=k), x, g)
    n = np.array([[i, j] for i in range(-40, 41) for j in range(-3, 4)])
    for rho, image in zip(p.rho, p.image):
        assert np.max(np.abs((image-rho)/nks - np.round((image-rho)/nks))) \
                < 1e-10
        for i in range(2):
            for j in range(2):
                every = np.linalg.norm((rho+n*nks+x[i]-x[j])@a, axis=1)
                d = np.linalg.norm((image[i, j]+x[i]-x[j])@a)
                assert abs(d - np.min(every)) < 1e-10
