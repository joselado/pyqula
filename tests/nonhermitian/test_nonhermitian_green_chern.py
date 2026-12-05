"""The Chern number of a non-Hermitian Hamiltonian from the Green's
function (topologytk.green.berry_green_kfunction, which every non-Hermitian
curvature goes through), against the winding of z - H over the whole
contour (topologytk.greenwinding, hermitian=False).

The model has a loss on one sublattice only and a non-reciprocal first
neighbor hopping, so its spectrum is not symmetric under conjugation. The
Green's function route used to integrate the upper half of its contour and
take the imaginary part, which assumes that symmetry, and gave 1.168 and
0.832 for the two signs of the loss, where the winding gives 1.00002."""
import numpy as np
import pytest

from pyqula import geometry, topology
from pyqula.topologytk import greenwinding as gw

I2 = np.identity(2)


def _model(loss, nonreciprocal):
    """Haldane model with i*loss on the first site of the cell and a
    hopping larger to the right than to the left"""
    g = geometry.honeycomb_lattice()
    def tij(r1, r2):
        dr = r2 - r1
        if abs(np.sqrt(dr.dot(dr)) - 1.) > 1e-3: return 0.
        if abs(dr[0]) < 1e-3: return 1.0 # a bond along y is reciprocal
        return 1.0 + nonreciprocal*np.sign(dr[0])
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True, tij=tij)
    h.add_haldane(0.2)
    h.add_onsite(0.05)
    r0 = h.geometry.r[0]
    h.add_onsite(lambda r: 1j*loss if np.linalg.norm(r - r0) < 1e-6 else 0.)
    return h


@pytest.mark.parametrize("loss", [0.3])
def test_green_chern_without_conjugation_symmetry_equals_the_winding(loss):
    """Measured at nk=nq=12: 1.001023 (Green's function) and 1.001130
    (winding), for both signs of the loss, and this test runs at loss
    0.3; the winding is 0.9999997 at
    nq=24, the Chern number of the Hermitian limit. The largest |Im E| is
    0.58, and the spectrum differs from its conjugate by up to 1.17."""
    h = _model(loss, 0.2)
    hk = h.get_hk_gen()
    es = np.array([np.linalg.eigvals(hk(k))
                   for k in h.geometry.get_kmesh(nk=12)])
    assert np.max(np.abs(es.imag)) > 0.5 # a non-Hermitian spectrum
    w = gw.window_chern(lambda z, q: z*I2 - hk(q), [-6., 0.], nq=12, nz=12,
                        hermitian=False, height=2.)
    c = topology.chern(h, mode="Green", nk=12, write=False)
    assert abs(c - w) < 1e-3
    assert abs(c - 1.) < 5e-3


def test_contour_encloses_an_eigenvalue_with_a_large_imaginary_part():
    """The circle through the start of the contour and zero must enclose
    every occupied eigenvalue. With a small bandwidth and a large loss an
    occupied eigenvalue sits near Re E = 0 with |Im E| = 0.8, and the start
    from the bandwidth alone leaves it out: at that k the curvature was
    -0.00009, where a circle of radius 100 gives -2.357, the same as the
    start of contour_start (measured to 1e-6)."""
    from pyqula.topologytk import green
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
                                                     non_hermitian=True)
    h.add_haldane(0.2)
    h.add_onsite(0.05)
    h = h*0.2
    r0 = h.geometry.r[0]
    h.add_onsite(lambda r: 0.8j if np.linalg.norm(r - r0) < 1e-6 else 0.)
    hk = h.get_hk_gen()
    ks = h.geometry.get_kmesh(nk=12)
    k0 = max(ks, key=lambda k: np.max(np.abs(np.linalg.eigvals(hk(k)).imag)))
    m = np.asarray(hk(k0))
    e = np.linalg.eigvals(m)
    emin = green.contour_start(m, non_hermitian=True)
    occ = e[e.real < 0.]
    assert np.all(np.abs(occ - emin/2.) < abs(emin)/2.) # inside the circle
    std = e.real.min() - np.ptp(e.real) # the start from the bandwidth alone
    assert np.any(np.abs(occ - std/2.) > abs(std)/2.) # which leaves one out
    fk = green.berry_green_kfunction(h, delta=1e-4)
    b, big, old = fk(k0), fk(k0, emin=-200.), fk(k0, emin=std)
    assert abs(b - big) < 1e-4*abs(big)
    assert abs(old - big) > 0.5*abs(big)
