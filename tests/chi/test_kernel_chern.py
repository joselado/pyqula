"""The Chern number of a collective mode from the null vectors of the kernel
K(q,w) = chi0(q,w)^-1 - V(q) of a response function (chitk/kernelchern.py).

The engine is checked on two kernels whose zeros and null vectors are known
exactly: w - H(q), whose null vectors are the Bloch eigenvectors, and
w - H0(q) - V (w - E_b)^-1 V, a Haldane model with one flat bath level per
site, whose zeros are the bands of the enlarged Hamiltonian
[[H0, V], [V, E_b]] and whose null vectors are the system part of its
eigenvectors. The bath there changes the Chern number of the lowest band
from 0 to 1, so the integer comes from the frequency-dependent
self-energy and not from H0.

The adaptors are checked against the routes they replace or reproduce: the
poles of the site-basis spin RPA of an onsite U against the magnon energies
of time-dependent Hartree-Fock (bsetk.spinflip.magnon_matrix), with a
sublattice imbalance that makes E(q) differ from E(-q), so that the sign
of the momentum is tested too; the null vector against the site-diagonal
spin-flip part of the TDHF eigenvector, which fixes the conjugation and so
the sign of the integer; and the responses against kondotk.momentchi and
the spinon mean field. An antiferromagnet in a staggered field is the case
with a de-excitation half, where dK/dw is indefinite: there the zero and
the null vector are checked against the eigenvector (X,Y) of the Casida
matrix, and the Y part is large enough for a wrong sign of it to fail."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk.spinflip import magnon_matrix
from pyqula.chitk import kernelchern as kc
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.spinon import SpinonHamiltonian

Q = np.array([0.13, 0.29, 0.]) # a generic momentum, off every mesh used
SHIFT = (0.03, 0.07)


def _overlap(a, b):
    return abs(np.vdot(a, b))/np.linalg.norm(a)/np.linalg.norm(b)


# ---------------------------------------------------------------- engine


def _haldane(t2, mass=0.):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    if mass != 0.: h.add_sublattice_imbalance(mass)
    return h


@pytest.mark.parametrize("t2", [0.1])
def test_linear_kernel_gives_the_bands_and_get_chern(t2):
    h = _haldane(t2)
    hk = h.get_hk_gen()
    def K(q, w): return w*np.identity(2) - hk(q)
    es, vs = kc.kernel_modes(K, Q, (-10., 10.))
    e0, u0 = np.linalg.eigh(hk(Q))
    assert np.allclose(es, e0, atol=1e-10)
    for n in range(2): assert _overlap(vs[n], u0[:, n]) > 1. - 1e-10
    c0 = kc.kernel_chern(K, (-10., 0.), nq=12)
    c1 = kc.kernel_chern(K, (0., 10.), nq=12)
    ref = h.get_chern(nk=20, write=False) # the lower band, occupied
    assert abs(round(ref)) == 1
    assert abs(c0 - round(ref)) < 1e-8
    assert abs(c1 + round(ref)) < 1e-8


# ------------------------------------------------- the magnet of an onsite U

_magnets = {}


def magnet(kane_mele=0.15, imbalance=0.):
    """A ferromagnet saturated along -z by its Zeeman field, with an
    onsite U only, so that the site-basis RPA is time-dependent
    Hartree-Fock and there is no Goldstone mode"""
    key = (kane_mele, imbalance)
    if key not in _magnets:
        h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1.0, 0.3])
        h.add_kane_mele(kane_mele)
        h.add_zeeman([0., 0., 3.0])
        if imbalance != 0.: h.add_sublattice_imbalance(imbalance)
        hmf = h.get_mean_field_hamiltonian(U=8.0, filling=0.5, mf="ferro",
                                           nk=8, tol=1e-10)
        assert np.allclose(hmf.get_vev("sz"), -1., atol=1e-8) # saturated
        _magnets[key] = hmf
    return _magnets[key]


# the two magnon bands are between 4.54 and 4.88 and between 5.05 and
# 5.95, and the spin-flip continuum starts at 7.08 or above
LOWER, UPPER, BOTH = (3.0, 4.96), (4.96, 7.0), (3.0, 7.0)


@pytest.mark.parametrize("nq", [6])
def test_magnon_chern_numbers(nq):
    hmf = magnet()
    K = kc.spin_rpa_kernel(hmf, T=1e-3) # on the mesh of the loop
    c0 = kc.kernel_chern(K, LOWER, nq=nq, shift=SHIFT)
    c1 = kc.kernel_chern(K, UPPER, nq=nq, shift=SHIFT)
    # c0 is the measurement, fixed against the TDHF eigenvectors below. The
    # two null vectors are independent vectors of the two-dimensional space
    # of S^+ on the two sites, so c1 = -c0 for any such pair, and the two
    # bands together give 0 whatever the vectors are (not asserted, since
    # it cannot fail); c1 checks that the upper window holds the upper band
    assert abs(c0 - 1.) < 1e-8 and abs(c1 + 1.) < 1e-8
    # the selection of one band inside a window that holds both
    assert abs(kc.kernel_chern(K, BOTH, bands=[0], nq=nq, shift=SHIFT)
               - c0) < 1e-8
    assert abs(kc.kernel_chern(K, BOTH, bands=[1], nq=nq, shift=SHIFT)
               - c1) < 1e-8
    Kf = kc.spin_rpa_kernel(hmf, T=1e-3, channel="full")
    assert abs(kc.kernel_chern(Kf, LOWER, nq=nq, shift=SHIFT) - c0) < 1e-8


# ------------------------------- an antiferromagnet: a de-excitation half


def test_goldstone_mode_is_a_zero_of_the_default_kernel():
    """The spin rotation is a zero mode of 1 - V chi0 on the k-mesh the
    mean field was converged on, so the kernels take that mesh by default.
    On a mesh of 10 the magnet converged at nk=3 has a gap of 0.20 at q=0,
    and its magnon energies are off by 23 per cent. The energies are the
    ones of time-dependent Hartree-Fock on the mesh of the loop"""
    from pyqula.chitk import responsewinding
    h = geometry.honeycomb_lattice().get_hamiltonian()
    hmf = h.get_mean_field_hamiltonian(U=4.0, filling=0.5, mf="antiferro",
                                       nk=3, tol=1e-10)
    K = kc.spin_rpa_kernel(hmf)
    zero, w = np.zeros(3), 1e-7 # chi0 is regular there
    assert np.min(np.abs(np.linalg.eigvalsh(K(zero, w)))) < 1e-8
    ginv, _ = responsewinding.spin_kernel(hmf)
    s = np.linalg.svd(ginv([w], zero)[0], compute_uv=False)
    assert s[-1] < 1e-8 < 0.1 < s[0]
    q = np.array([0.05, 0.02, 0.])
    es = kc.kernel_modes(K, q, (1e-3, 1.2))[0]
    ref = np.linalg.eigvals(magnon_matrix(hmf, Q=q, nk=3).M).real
    assert len(es) == 1
    assert np.min(np.abs(ref - es[0])) < 1e-8


def _ferromagnetic_chain(electrons):
    """Saturated ferromagnetic chain on 20 k-points"""
    h = geometry.chain().get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=20.0, filling=electrons/40.,
                                        mf="ferro", nk=20)


def test_the_kernels_need_the_occupations_of_the_loop():
    """The Goldstone mode is a zero of the kernel only with the occupations
    of the loop. An antiferromagnet converged at T=0.3 has its magnon at
    q=(1/8,0) at 0.4738, and at 0.4320 with sharp occupations. In a
    ferromagnetic chain whose Fermi level is filled to 0.4 the magnon at
    q=0.1 is at 0.3110, and at 0.1070 with that level filled to 1/2"""
    from pyqula.chitk import responsewinding
    h = geometry.honeycomb_lattice().get_hamiltonian()
    hmf = h.get_mean_field_hamiltonian(U=4.0, filling=0.5, mf="antiferro",
                                       nk=4, T=0.3)
    metal = _ferromagnetic_chain(3.8)
    for m in (hmf, metal):
        for f in (kc.spin_rpa_kernel, responsewinding.spin_kernel):
            with pytest.raises(ValueError, match="h.temperature"):
                f(m)


@pytest.mark.parametrize("electrons", [4., 3.8])
def test_magnon_of_a_metal_with_a_partly_filled_level(electrons):
    """The levels at +k_F and -k_F hold what is left of the electrons, one
    half of them or another fraction. The magnon of the saturated
    ferromagnet is the zero of 1 - U/N sum_k f_k/(D_k - w), with f_k the
    filling of the band at k and D_k the energy of the spin flip. Sharp
    occupations hold one half too, another fraction needs the temperature
    of the loop"""
    H = _ferromagnetic_chain(electrons)
    N, U, q = 20, 20., 0.1
    k = np.arange(N)/N
    e = 2.*np.cos(2.*np.pi*k)
    f = np.zeros(N)
    f[9:12] = 1. # the bottom of the band, at k = 1/2
    f[[8, 12]] = (electrons - 3.)/2.
    D = 2.*np.cos(2.*np.pi*(k + q)) - e + U*electrons/N
    for T in ([0.] if electrons == 4. else []) + [H.temperature]:
        K = kc.spin_rpa_kernel(H, T=T)
        es = kc.kernel_modes(K, [q, 0., 0.], (1e-3, 0.9))[0]
        assert len(es) == 1
        assert abs(1. - U/N*np.sum(f/(D - es[0]))) < 1e-4


def test_antiferromagnet_zero_is_the_casida_mode():
    """With a staggered field the Neel state has its Goldstone mode gapped,
    and the Casida matrix of magnon_matrix has a de-excitation half, so
    the transitions of the kernel have both signs of f_a - f_b and dK/dw
    is indefinite. The TDHF block is the one in which S^- creates the
    mode, the lowering channel. The zero is its lowest positive energy,
    and the null vector is the site part of the lifted eigenvector: the
    resonant part X on the pairs (el, ho) plus the antiresonant part Y on
    the pairs (hoA, elA), an occupied state at k+Q and an empty one at k"""
    h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1.0, 0.3])
    h.add_kane_mele(0.15)
    h.add_antiferromagnetism(0.3)
    h.add_sublattice_imbalance(0.4)
    nk = 6 # the mean field, the kernel and the TDHF share this mesh
    hmf = h.get_mean_field_hamiltonian(U=6.0, filling=0.5, mf="antiferro",
                                       nk=nk, tol=1e-10)
    sz = hmf.get_vev("sz")
    assert abs(sz[0] + sz[1]) < 1e-8 and abs(sz[0]) > 0.5
    K = kc.spin_rpa_kernel(hmf, nk=nk, T=1e-3, channel="lowering")
    for q in (Q, np.array([0.03, 0.07, 0.])):
        p = magnon_matrix(hmf, Q=q, nk=nk)
        assert p.n2 > 0
        w, c = np.linalg.eig(p.M)
        assert np.max(np.abs(w.imag)) < 1e-9 # a stable reference
        i = np.argmin(np.where(w.real > 0., w.real, np.inf))
        x, y = c[:p.n1, i], c[p.n1:, i]
        assert np.linalg.norm(y) > 0.1*np.linalg.norm(x) # Y matters
        el, ho = p.pb.el[p.m1], p.pb.ho[p.m1]
        elA, hoA = p.pb.elA[p.m2], p.pb.hoA[p.m2]
        phi = np.array([np.sum(x*el[:, 2*s+1]*np.conj(ho[:, 2*s]))
                        + np.sum(y*hoA[:, 2*s+1]*np.conj(elA[:, 2*s]))
                        for s in range(2)]) # the element (s down, s up)
        lo, hi = K.continuum(q)
        assert abs(hi - np.min(p.pb.dE[p.m1])) < 1e-12
        es, vs = kc.kernel_modes(K, q, (1e-3, 0.8*hi))
        assert len(es) == 1 and abs(es[0] - w[i].real) < 1e-9
        assert _overlap(vs[0], phi) > 1. - 1e-9


# ------------------------------------------------------ the Kondo lattice

_kondos = {}


def kondo(t2):
    """A honeycomb Kondo insulator, two moments per cell, with a Haldane
    term on the conduction electrons that breaks time reversal"""
    if t2 not in _kondos:
        hc = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
        hc.add_haldane(t2)
        h = KondoLatticeHamiltonian(hc)
        n = len(h._kondo_pairs)
        _kondos[t2] = h.get_mean_field_hamiltonian(J=4.0, filling=0.5, nk=12,
                mf=([1.0+0j]*n, [0.0]*n), tol=1e-8, maxiter=4000)
    return _kondos[t2]


def test_moment_kernel_is_moment_spinchi():
    h = kondo(0.2)
    U = np.array([[-2.0, 0.3], [0.3, -2.0]])
    nk, w = 10, 1.2 # below the continuum, which starts at 1.69
    q = np.array([0.3, 0.2, 0.]) # on the mesh, where the two sums coincide
    K = kc.moment_rpa_kernel(h, U=U, nk=nk, T=1e-3)
    e, chi = h.get_moment_spinchi(q=-q, energies=[w], U=U, nk=nk,
                                  delta=1e-8, T=1e-3)
    e, chi0 = h.get_moment_spinchi(q=-q, energies=[w], nk=nk, delta=1e-8,
                                   T=1e-3)
    assert np.max(np.abs(chi[0])) > 0.1
    assert np.allclose(K.bare(q, w), chi0[0], atol=1e-6)
    assert np.allclose(K.response(q, w), chi[0], atol=1e-6)
    # a residual interaction that is not even in q, so that the kernel at
    # the momentum q of the mode has to evaluate it at -q
    def Uq(k):
        c = 0.3*np.exp(2j*np.pi*k[0])
        return np.array([[-2.0, c], [np.conj(c), -2.0]])
    assert np.max(np.abs(Uq(q) - Uq(-q))) > 0.1
    K = kc.moment_rpa_kernel(h, U=Uq, nk=nk, T=1e-3)
    e, chi = h.get_moment_spinchi(q=-q, energies=[w], U=Uq, nk=nk,
                                  delta=1e-8, T=1e-3)
    assert np.allclose(K.response(q, w), chi[0], atol=1e-6)


def test_moment_kernel_takes_the_temperature_of_the_loop():
    """Without T the bubble has the occupations of the loop, as
    get_moment_spinchi, and not those of zero temperature"""
    chain = geometry.chain().get_hamiltonian(has_spin=True)
    h = KondoLatticeHamiltonian(chain).get_mean_field_hamiltonian(J=3.0,
            filling=0.5, nk=12, mf=(1.0, 0.0), T=0.3, tol=1e-8)
    q, w = np.array([0.25, 0., 0.]), 0.4
    chi = h.get_moment_spinchi(q=-q, energies=[w], nk=12, delta=1e-8)[1]
    bare = kc.moment_rpa_kernel(h, nk=12).bare(q, w)
    assert np.allclose(bare, chi[0], atol=1e-6)
    cold = kc.moment_rpa_kernel(h, nk=12, T=0.).bare(q, w)
    assert np.max(np.abs(cold - bare)) > 1e-3


# with U' = -4 one spin exciton is bound below the continuum, between 0.60
# and 1.36, and the second one starts at 1.51 (at K)
KONDO_WINDOW = (0.01, 1.43)


@pytest.mark.parametrize("t2,nk,nq,sign", [(0.2, 8, 6, 1.)])
def test_kondo_spin_exciton_chern_number(t2, nk, nq, sign):
    K = kc.moment_rpa_kernel(kondo(t2), U=-4.0, nk=nk, T=1e-3)
    c = kc.kernel_chern(K, KONDO_WINDOW, nq=nq, shift=SHIFT)
    assert abs(c - sign) < 1e-8


def test_a_touching_on_the_default_mesh_is_refused():
    """With no Haldane term the two spin excitons touch at K and K'
    (1.53057), and the second one goes into the continuum at Gamma, so no
    window holds a fixed number of zeros. An unshifted mesh that holds K,
    nq=6 or the default nq=12, refuses the lowest band as degenerate with
    the second one; nq=10 misses K and returns an integer with no error,
    which is why the default is 12. The gap of its record, taken on the
    points of the mesh, is 0.14 there, as large as the one of the gapped
    case with t2=0.2, so only a second nq tells"""
    K = kc.moment_rpa_kernel(kondo(0.0), U=-4.0, nk=8)
    window = (0.01, 1.5661) # above the touching, below the continuum
    es = kc.kernel_modes(K, [1./3., 1./3., 0.], window)[0]
    assert len(es) == 2 and abs(es[1] - es[0]) < 1e-9
    for kw in (dict(nq=6), dict()):
        with pytest.raises(ValueError, match="degenerate"):
            kc.kernel_chern(K, window, bands=[0], **kw)
    r = kc.kernel_chern(K, window, bands=[0], nq=10, full_output=True)
    assert abs(r.chern - round(r.chern)) < 1e-8
    assert r.gap > 0.1 # the gap on the mesh does not see it either


# ------------------------------------------------------- the spinon RPA


def test_spinon_bond_kernel_is_get_spinchi_full():
    """The kernel of a gapped chiral spinon state, whose vertex is the
    exchange J(q), against the dressed response of the spinon mean field;
    and the uniform S^+ of the spin singlet, which couples to no
    transition, is left out of the kernel at q=0"""
    g = geometry.honeycomb_lattice()
    ansatz = g.get_hamiltonian(has_spin=True)
    ansatz.add_haldane(0.2) # holds imaginary second-neighbor hoppings
    h = SpinonHamiltonian(g).get_mean_field_hamiltonian(J1=1.0, J2=0.5,
            decoupling="bond", ansatz=ansatz, mix=0.5, tol=1e-7,
            T=0.01, nk=12)
    nk = 12
    K = kc.spin_rpa_kernel(h, nk=nk, T=1e-3)
    q = np.array([1./6., 1./12., 0.]) # on the mesh
    lo, hi = K.continuum(q)
    assert hi > 0.3 # gapped spinons
    w = 0.5*hi
    e, chi = h.get_spinchi_full(q=-q, energies=[w], nk=nk, delta=1e-8, T=1e-3)
    c = chi[0]
    x, y = slice(0, 2), slice(2, 4)
    ref = c[x, x] + c[y, y] - 1j*c[x, y] + 1j*c[y, x] # S^+ S^-
    assert np.max(np.abs(ref)) > 0.1
    assert np.allclose(K.response(q, w), ref, atol=1e-6)
    B = K.basis(np.zeros(3))
    assert B is not None and B.shape == (2, 1)
    assert abs(np.vdot(np.ones(2)/np.sqrt(2.), B[:, 0])) < 1e-8
