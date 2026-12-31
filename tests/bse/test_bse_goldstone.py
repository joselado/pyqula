"""The branch of excitations of the full Bethe-Salpeter equation. Without
spin-orbit coupling a magnetic mean field has a Goldstone mode at zero
energy at Q=0, between the excitations and their mirror images, so rounding
alone must not decide whether it is returned."""
import numpy as np
import pytest

from testutils import gapped_honeycomb
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
from pyqula.bsetk.solve import BSE, solve_pseudo_hermitian
from pyqula.bsetk.spinflip import magnon_energies, magnon_spectrum

NK = 3


def _magnet(sign, i, **kwargs):
    """Mean field of the honeycomb lattice at half filling, with the site n
    polarized along sign[n] times an axis that depends on i, which changes
    the rounding only"""
    axis = np.random.default_rng(i).normal(size=3)
    axis = axis/np.linalg.norm(axis)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    seed = h.copy()*0.
    seed.add_zeeman(lambda r: list(5.*sign[seed.geometry.get_index(r)]*axis))
    return h.get_mean_field_hamiltonian(nk=NK, filling=0.5, mf=seed,
            tol=1e-11, mix=0.5, **kwargs)


@pytest.mark.parametrize("J1,lowest", [
    (-1., 0.),  # a stable ferromagnet
    (0., -0.594348),  # the Hubbard model prefers the antiferromagnet
])
def test_a_saturated_ferromagnet_is_its_tamm_dancoff_problem(J1, lowest):
    """Every pair of a fully polarized ferromagnet flips the same spin, so
    the coupling to the de-excitations is zero and the two equations have
    the same excitons: the Goldstone mode, and the negative energy of the
    optical magnon when the ferromagnet is not a minimum of the energy"""
    for i in range(8):
        h = _magnet([1., 1.], i, U=20., J1=J1)
        full, tda = BSE(h, nk=NK), BSE(h, nk=NK, tda=True)
        assert len(full.energies) == full.pairs.npair
        assert np.max(np.abs(full.energies - tda.energies)) < 1e-6
        assert np.min(np.abs(tda.energies)) < 1e-6
        assert abs(tda.energies[0] - lowest) < 1e-5
        assert np.allclose(np.sum(np.abs(full.amplitudes)**2, axis=1), 1.)
        only = BSE(h, nk=NK, vectors=False).energies
        assert np.max(np.abs(only - full.energies)) < 1e-6


def test_an_imaginary_mode_is_kept_in_any_unit_of_energy():
    """U on a non-magnetic insulator, large enough for a magnetic
    instability: the magnetization grows along any of the three axes, so
    three modes are imaginary, and the other pairs keep their exciton. The
    tolerance that tells a zero mode from them is in the units of the
    matrix"""
    h = gapped_honeycomb(mass=0.8)
    b = BSE(h, V=density_interaction(h, U=7.), nk=NK)
    assert len(b.energies) == b.pairs.npair
    assert np.sum(b.energies.imag > 1.) == 3
    s = 1e-12
    small = solve_pseudo_hermitian(s*b.get_matrix(), positive=True)[0]/s
    assert np.max(np.abs(np.sort_complex(small)
                         - np.sort_complex(b.energies))) < 1e-6


def test_a_field_shifts_the_unstable_triplet():
    """A Zeeman field commutes with the Hamiltonian and with U, so it moves
    the three imaginary modes of the same insulator by their spin only, by
    0 and by plus and minus the splitting 2B. Each mode comes once, as the
    member of its conjugate pair that grows, in the exciton and in the
    magnon solvers"""
    B = 0.2
    h = gapped_honeycomb(mass=0.8)
    V = density_interaction(h, U=7.)
    growth = np.max(BSE(h, V=V, nk=NK).energies.imag)
    h.add_zeeman([0., 0., B])
    ref = np.array([-2*B, 0., 2*B]) + 1j*growth
    for es in (BSE(h, V=V, nk=NK).energies,
               magnon_energies(h, V=V, nk=NK, channel="all"),
               magnon_spectrum(h, V=V, nk=NK, channel="all")[0]):
        es = es[np.abs(es.imag) > 1e-3]
        assert len(es) == 3
        assert np.max(np.abs(es[np.argsort(es.real)] - ref)) < 1e-6


def test_every_pair_gives_its_own_excitation():
    """Decoupled pairs [[d+a,b],[-b,d-a]] have the excitations
    d + sqrt(a^2-b^2), with the imaginary root of positive sign when b is
    above a. Two unstable pairs at different d and a stable one"""
    a, b = np.array([1., 1., 2.]), np.array([1.2, 1.3, 0.5])
    d = np.array([0.5, 0.3, 0.])
    M = np.block([[np.diag(d+a), np.diag(b)], [-np.diag(b), np.diag(d-a)]])
    es = solve_pseudo_hermitian(M, positive=True)[0]
    ref = d + np.sqrt(a**2 - b**2 + 0j)
    assert np.allclose(np.sort_complex(es), np.sort_complex(ref))


def test_the_default_mesh_keeps_the_goldstone_mode():
    """Without spin-orbit coupling the two transverse modes of an
    antiferromagnet cost no energy at Q=0. The kernel is the derivative of
    the mean field only on the k-mesh of its loop, so this holds at the
    default of the excitons only when they take that mesh"""
    h = _magnet([1., -1.], 0, U=3.5)
    assert np.max(np.abs(h.get_exciton_energies(n=2))) < 1e-3
    es = h.get_exciton_bands(qpath=[[0., 0., 0.]], nq=1, n=2)[1]
    assert np.max(np.abs(es)) < 1e-3
    assert np.min(np.abs(h.get_exciton_energies(n=2, nk=10))) > 1e-2


def test_the_goldstone_mode_after_a_loop_on_a_quantics_grid():
    """A loop with integration="qtci" runs on a power of two of k-points, and
    the excitons and the magnons are the derivative of that mean field on its
    own mesh, whatever nk was asked"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h = h.get_mean_field_hamiltonian(U=3.5, nk=NK, filling=0.5, tol=1e-9,
            mf="antiferro", mix=0.5, integration="qtci", tolerance=1e-10)
    assert np.min(np.abs(h.get_exciton_energies(n=2))) < 2e-3
    assert np.min(np.abs(h.get_magnon_energies(n=2))) < 2e-3


@pytest.mark.parametrize("above", [-1e-12, 0., 1e-15])
def test_an_antiferromagnet_keeps_its_double_zero(above):
    """The zero mode of an antiferromagnet is a double root of the matrix,
    [[a,b],[-b,-a]] at b=a for one pair, and the exact energies
    sqrt(a^2-b^2) of a set of such pairs are the reference. A b above a by
    no more than the rounding is a zero mode and not an imaginary one"""
    a = np.linspace(1., 3., 12)
    b = 0.5*a
    b[0] = a[0] + above
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(12, 12)))[0]
    A, B = u@np.diag(a)@u.T, u@np.diag(b)@u.T
    es, ws = solve_pseudo_hermitian(np.block([[A, B], [-B, -A]]),
                                    positive=True)
    assert len(es) == 12 and np.max(np.abs(es.imag)) == 0.
    ref = np.sqrt(np.maximum(a**2 - b**2, 0.))
    assert np.max(np.abs(np.sort(es.real) - np.sort(ref))) < 2e-7


def test_a_mass_added_after_the_loop_is_refused():
    """A sublattice mass keeps the rotation of the spin, so the Goldstone
    mode of the antiferromagnet stays at zero with the mass in the loop. With
    the mass added after it, the lowest exciton was at 1.44. An interaction
    given by hand is dressed on any Hamiltonian"""
    def loop(mass):
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_sublattice_imbalance(mass)
        return h.get_mean_field_hamiltonian(U=4., nk=4, filling=0.5,
                tol=1e-9, mf="antiferro")
    assert np.min(np.abs(loop(1.).get_exciton_energies(n=2))) < 1e-3
    h = loop(0.)
    h.add_sublattice_imbalance(1.)
    for kw in (dict(), dict(nk=NK), dict(tda=True, solver="iterative")):
        with pytest.raises(ValueError, match="changed after its mean-field"):
            h.get_exciton_energies(**kw)
    W = density_interaction(h, U=4.)
    assert np.all(np.isfinite(h.get_exciton_energies(V=W, nk=NK)))
