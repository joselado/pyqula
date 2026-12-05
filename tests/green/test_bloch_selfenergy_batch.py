"""greentk.selfenergy.bloch_selfenergy_batch must answer, for a whole set
of energies at once, exactly what bloch_selfenergy answers one at a time.

Only a 1d first-neighbour Hamiltonian solved by decimation actually
batches (one numba prange-parallel Sancho-Rubio call for the whole set);
everything else falls back to a loop, so the contract this file pins is
that the two branches are indistinguishable from the outside.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.greentk.selfenergy import bloch_selfenergy, bloch_selfenergy_batch


ENERGIES = np.array([-0.4, -0.05, 0.0, 0.13, 0.62])


def _scalar(h, es, **kwargs):
    out = [bloch_selfenergy(h, energy=e, **kwargs) for e in es]
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]))


@pytest.mark.parametrize("gtype", ["surface"])
def test_batch_matches_scalar_on_the_batched_branch(gtype):
    """A superconducting chain: 1d, first-neighbour, mode='adaptive' --
    the one shape that goes through green_renormalization_jit_batch."""
    h = geometry.chain().get_hamiltonian()
    h.shift_fermi(1.); h.add_swave(0.1)
    kwargs = dict(delta=1e-3, mode="adaptive", gtype=gtype)
    gr, sr = _scalar(h, ENERGIES, **kwargs)
    gb, sb = bloch_selfenergy_batch(h, ENERGIES, **kwargs)
    assert gb.shape == gr.shape and sb.shape == sr.shape
    assert np.max(np.abs(gb-gr)) == 0.
    assert np.max(np.abs(sb-sr)) == 0.


def _diamond():
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    return h


def _mesh_green(h, z, nk):
    """(1/N) sum_k (z - H_k)^-1 on the uniform nk^3 mesh"""
    hk = h.get_hk_gen()
    iden = np.identity(h.intra.shape[0])
    ks = np.linspace(0., 1., nk, endpoint=False)
    out = 0.
    for a in ks:
        for b in ks:
            for c in ks:
                out = out + np.linalg.inv(z*iden - hk([a, b, c]))
    return out/nk**3


@pytest.mark.parametrize("half", ["lower"])
def test_the_tetrahedra_at_a_complex_energy_converge_to_the_mesh_mean(half):
    """An independent route, in the lower half plane: far from the real axis
    the plain mean of (z - H_k)^-1 over a uniform mesh converges fast, and
    the tetrahedra approach it with their error of second order in 1/nk.
    The crystal has a gap and no band crossing, where the sorted bands
    would be interpolated with a kink, and a field along y, so that the
    Green's function is not a symmetric matrix and the lower half plane
    tells the Hermitian conjugate from the plain one"""
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(1.0)
    h.add_exchange([0.2, 0.3, 0.1])
    z, delta = 0.3+0.8j, 0.05
    if half == "lower": z, delta = np.conj(z), -delta
    ref = _mesh_green(h, z+1j*delta, 14)
    err = [np.max(np.abs(bloch_selfenergy(h, energy=z, delta=delta, nk=nk,
           mode="triangle")[0]-ref)) for nk in [6, 12]]
    assert err[1] < 2e-2*np.max(np.abs(ref))
    assert err[1] < 0.4*err[0]
    assert np.max(np.abs(ref-ref.T)) > 5.*err[1] # the transpose is seen


def test_the_tetrahedra_refuse_the_real_axis():
    """On the real axis the real part of the simplex Green's function has
    logarithmic divergences. The message names the energy and the delta
    that were passed, not their sum. An imaginary part of the energy that
    cancels delta up to the rounding is the real axis too, and a small
    broadening that was asked for is not"""
    h = _diamond()
    with pytest.raises(ValueError, match="off the real axis") as info:
        bloch_selfenergy(h, energy=0.3-0.05j, delta=0.05, mode="triangle",
                         nk=4)
    assert "0.3-0.05j" in str(info.value) and "delta=0.05" in str(info.value)
    with pytest.raises(ValueError, match="off the real axis"):
        bloch_selfenergy_batch(h, ENERGIES, delta=0., mode="triangle", nk=4)
    assert abs(-0.3+(0.1+0.2)) > 0. # 5.6e-17, what the rounding leaves
    with pytest.raises(ValueError, match="off the real axis"):
        bloch_selfenergy(h, energy=0.3-0.3j, delta=0.1+0.2, mode="triangle",
                         nk=4)
    g = bloch_selfenergy(h, energy=0.3-0.3j, delta=0.3+1e-9, mode="triangle",
                         nk=4)[0]
    g0 = bloch_selfenergy(h, energy=0.3, delta=(0.3+1e-9)-0.3,
                          mode="triangle", nk=4)[0]
    assert np.all(np.isfinite(g)) and np.max(np.abs(g-g0)) == 0.
