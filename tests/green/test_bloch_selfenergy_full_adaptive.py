import numpy as np
from scipy.special import ellipk

from pyqula import geometry, algebra, embedding, green
from pyqula.greentk.selfenergy import bloch_selfenergy

# mode="full_adaptive" approximates the bulk Green's function of a periodic
# Hamiltonian by adaptively integrating inv(E+i*delta-H(k)) over the
# Brillouin zone. Its definition is therefore its own oracle: the same
# integral evaluated on a dense uniform mesh. No reference number is
# pinned; what is asserted is that the caller's `error` actually controls
# the answer and that the answer converges to the definition as `error` is
# tightened. The 2D branch used to pass a hardcoded eps=0.1 to the
# integrator, so the returned Green's function was bit-identical for every
# `error` and ~50% off on some entries.

ENERGY, DELTA = 0.3, 0.1


def brute_force_bulk_green(h, nk=400):
    """Uniform-mesh Brillouin-zone average of inv(E+i*delta-H(k)), i.e.
    the quantity full_adaptive is an adaptive quadrature of."""
    hk = h.get_hk_gen()
    n = h.intra.shape[0]
    e = np.identity(n)*(ENERGY + 1j*DELTA)
    ks = np.linspace(0., 1., nk, endpoint=False)
    acc = np.zeros((n, n), dtype=np.complex128)
    for kx in ks:
        for ky in ks:
            acc = acc + algebra.inv(e - hk([kx, ky]))
    return acc/nk**2


def test_full_adaptive_2d_honours_error():
    """Tightening `error` must both change the answer and move it closer
    to the Brillouin-zone integral it approximates."""
    h = geometry.square_lattice().get_hamiltonian()
    ref = brute_force_bulk_green(h)
    gs = {}
    for error in [1e-2, 1e-4]:
        g, _ = bloch_selfenergy(h, energy=ENERGY, delta=DELTA,
                                mode="full_adaptive", error=error)
        gs[error] = np.array(g)
    loose = np.max(np.abs(gs[1e-2]-ref))
    tight = np.max(np.abs(gs[1e-4]-ref))
    # the argument is live at all
    assert np.max(np.abs(gs[1e-2]-gs[1e-4])) > 0.
    # and tightening it helps by more than a rounding error
    assert tight < loose/10.
    # the tight answer really is the BZ integral
    assert tight < 1e-3*max(1., np.max(np.abs(ref)))


def test_the_generator_is_the_sum_over_the_same_mesh():
    """green.green_generator sums the Green's function over the bands of a
    mesh, and mode="full" the inverses on the same mesh, so every element
    of the two is equal, for a Hamiltonian whose Green's function is not
    symmetric. dos_impurity takes either of them, for an impurity that
    couples the two spins"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.23)
    h.add_exchange([0.31, -0.17, 0.4])
    h.add_haldane(0.11)
    out = green.green_generator(h, nk=8)(ENERGY, delta=DELTA)
    ref = bloch_selfenergy(h, energy=ENERGY, delta=DELTA, nk=8, mode="full")
    assert np.max(np.abs(ref[0] - ref[0].T)) > 1e-2
    for (a, b) in zip(out, ref): # the Green's function and the selfenergy
        assert np.max(np.abs(np.array(a) - np.array(b))) < 1e-10
    vc = np.array(h.intra)
    vc[0, 1] += -1.3j # 1.3 sigma_y on one site
    vc[1, 0] += 1.3j
    kw = dict(vc=vc, energies=[ENERGY], delta=DELTA, nk=8, write=False)
    (_, d0) = embedding.dos_impurity(h, use_generator=True, **kw)
    (_, d1) = embedding.dos_impurity(h, mode="full", **kw)
    assert abs(d0[0] - d1[0]) < 1e-10


def test_full_adaptive_outside_the_band():
    """Above the band the Green's function is smooth in k. The one of the
    chain is 1/sqrt(z^2-4), and the one of the square lattice is
    2 K(16/z^2)/(pi z), here at a real z"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    z = 2.5 + 1e-2j
    g = h.get_gf(energy=z.real, delta=z.imag, mode="full_adaptive")[0, 0]
    assert abs(g - 1./np.sqrt(z**2 - 4.)) < 1e-3
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    g = h.get_gf(energy=5., delta=1e-6, mode="full_adaptive")[0, 0]
    assert abs(g - 2.*ellipk(16./25.)/(5.*np.pi)) < 1e-3
