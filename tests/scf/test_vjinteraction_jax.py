import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from pyqula import geometry
from pyqula.scftk.spinspin import VJinteraction


def _biased_hamiltonian_and_guess(h0, seed, bias=.8):
    """Same construction as test_densitydensity_jax.py's helper: bias the
    Hamiltonian itself (not just the mean-field guess) along a random
    direction, so the SU(2) spin-rotation symmetry of the exchange/Hubbard
    mean field is broken and the fixed point is an isolated point rather
    than a whole marginal manifold -- otherwise Newton's Jacobian is
    singular along that direction and convergence is slow or stalls."""
    rng = np.random.default_rng(seed)
    v = rng.random(3) - .5
    v = 2 * v / np.sqrt(v.dot(v))
    mf = h0.copy()
    mf.add_exchange([v, -v])  # initial guess
    h1 = h0.copy()
    h1.add_exchange(bias * v)  # bias, breaks the marginal direction
    return h1, mf


def test_vjinteraction_jax_vu_only_matches_numpy_engine():
    """With no exchange (J1=J2=J3=J1x=J1y=J1z=0), VJinteraction's use_jax=True
    path must converge to the same physics as its own plain-mixing numpy
    engine for a plain U interaction."""
    g = geometry.bichain()
    h0 = g.get_hamiltonian()
    h1, mf0 = _biased_hamiltonian_and_guess(h0, seed=0)

    scf_np = VJinteraction(h1.copy(), nk=20, fermi=0.0, U=2.0, mf=mf0.copy(),
            tol=1e-6, verbose=0)
    scf_jax = VJinteraction(h1.copy(), nk=20, fermi=0.0, U=2.0, mf=mf0.copy(),
            tol=1e-6, verbose=0, use_jax=True, solver="newton")

    assert scf_np.converged and scf_jax.converged
    assert abs(scf_np.total_energy - scf_jax.total_energy) < 1e-4
    diff = np.max(np.abs(scf_np.mf[(0, 0, 0)] - scf_jax.mf[(0, 0, 0)]))
    assert diff < 1e-3


def test_vjinteraction_jax_combined_v_and_anisotropic_j_matches_numpy_engine():
    """V (U) + isotropic J1 + anisotropic J1x/J1y/J1z all active together in
    the same SCF loop -- exercises the vz/vx/vy multi-channel combination
    and the rotate-decouple-rotate-back trick for the x/y channels."""
    g = geometry.bichain()
    h0 = g.get_hamiltonian()
    h1, mf0 = _biased_hamiltonian_and_guess(h0, seed=2)
    kwargs = dict(U=1.5, J1=-0.7, J1x=0.2, J1y=-0.1, J1z=0.3)

    scf_np = VJinteraction(h1.copy(), nk=20, fermi=0.0, mf=mf0.copy(),
            tol=1e-6, verbose=0, **kwargs)
    scf_jax = VJinteraction(h1.copy(), nk=20, fermi=0.0, mf=mf0.copy(),
            tol=1e-6, verbose=0, use_jax=True, solver="newton", **kwargs)

    assert scf_np.converged and scf_jax.converged
    assert abs(scf_np.total_energy - scf_jax.total_energy) < 1e-4
    diff = np.max(np.abs(scf_np.mf[(0, 0, 0)] - scf_jax.mf[(0, 0, 0)]))
    assert diff < 1e-3


def test_vjinteraction_jax_filling_target_hamiltonian_matches_numpy_engine():
    """Regression test for a real bug found during development: the numpy
    engine shifts every SCF iterate (hence its final scf.hamiltonian) by
    -fermi so the Fermi level sits at 0 under a filling target: see
    spinspin._run_anisotropic_scf's callback_h. generic_vjinteraction_jax's
    own step function computes dm/es/occ directly against mu_eff without
    needing any such shift, but its *returned* h_final must still apply the
    same -fermi shift afterward, or its raw .intra would differ from the
    numpy engine's by a uniform +fermi diagonal offset on every site/spin
    even though total_energy and scf.mf (the mean-field contribution alone,
    unaffected either way) already agreed exactly -- caught by comparing
    scf.hamiltonian.intra directly (not just total_energy) on a
    symmetry-broken (non-marginal) honeycomb Hubbard+exchange system, where
    the fixed point is isolated enough that both engines must land on the
    same one, not just the same energy."""
    g = geometry.honeycomb_lattice()
    h0 = g.get_hamiltonian(has_spin=True)
    h1, mf0 = _biased_hamiltonian_and_guess(h0, seed=0)

    scf_np = VJinteraction(h1.copy(), U=4.0, J1=-0.5, filling=0.5, nk=6,
            mf=mf0.copy(), tol=1e-6, verbose=0)
    scf_jax = VJinteraction(h1.copy(), U=4.0, J1=-0.5, filling=0.5, nk=6,
            mf=mf0.copy(), tol=1e-6, verbose=0, use_jax=True,
            solver="newton")

    assert scf_np.converged and scf_jax.converged
    assert abs(scf_np.total_energy - scf_jax.total_energy) < 1e-6
    diff_intra = np.max(np.abs(scf_np.hamiltonian.intra - scf_jax.hamiltonian.intra))
    assert diff_intra < 1e-4


def test_vjinteraction_jax_error_gradient_matches_newton():
    """solver="error_gradient" and solver="newton" solve the same fixed point two
    different ways (least-squares residual minimization vs. Newton root-
    finding) -- on this biased, non-marginal system they must land on the
    same isolated solution, not just the same energy."""
    g = geometry.bichain()
    h0 = g.get_hamiltonian()
    h1, mf0 = _biased_hamiltonian_and_guess(h0, seed=2)
    kwargs = dict(U=1.5, J1=-0.7, J1x=0.2, J1y=-0.1, J1z=0.3)

    scf_newton = VJinteraction(h1.copy(), nk=20, fermi=0.0, mf=mf0.copy(),
            tol=1e-6, verbose=0, use_jax=True, solver="newton", **kwargs)
    scf_error_gradient = VJinteraction(h1.copy(), nk=20, fermi=0.0, mf=mf0.copy(),
            tol=1e-6, verbose=0, use_jax=True, solver="error_gradient", **kwargs)

    assert scf_newton.converged and scf_error_gradient.converged
    assert abs(scf_newton.total_energy - scf_error_gradient.total_energy) < 1e-6
    diff = np.max(np.abs(scf_newton.mf[(0, 0, 0)] - scf_error_gradient.mf[(0, 0, 0)]))
    assert diff < 1e-5


def test_rotation_formulas_agree_between_numpy_and_jax_engines():
    """spinspin._block_rotate/_rot_dict/_rot_dm (numpy, module-level -- used
    by the plain SCF loop) and vjinteraction_jax._block_rotate_jax/
    _rot_dict_jax/_rot_dm_jax (JAX ports of the identical formula, needed
    since this module must stay importable without jax, so the numpy
    versions can't just call into jax.numpy) are two independent
    implementations of the same math, kept in sync only by this test rather
    than by sharing code -- this repo has already hit a real bug in exactly
    this rotation-formula code path once (the RPA Goldstone-theorem vertex
    sign error), so a future fix applied to only one of the two copies
    should fail this test rather than silently drift."""
    from pyqula.scftk import spinspin
    from pyqula.scftk import vjinteraction_jax as vjj
    from pyqula.rotate_spin import build_rotation_matrix

    rng = np.random.default_rng(0)
    n_orb = 3  # spinful sites -> matrices are (2*n_orb, 2*n_orb)
    n = 2 * n_orb

    def random_hermitian():
        m = rng.random((n, n)) - 0.5 + 1j * (rng.random((n, n)) - 0.5)
        return m + m.conj().T

    dd = {(0, 0, 0): random_hermitian(), (1, 0, 0): random_hermitian()}
    R = build_rotation_matrix(1, **spinspin._AXIS_ROTATION["x"])
    dd_j = {k: jnp.asarray(v) for k, v in dd.items()}
    R_j = jnp.asarray(R, dtype=jnp.complex128)

    for k in dd:
        diff = np.max(np.abs(spinspin._block_rotate(dd[k], R)
                - np.asarray(vjj._block_rotate_jax(dd_j[k], R_j))))
        assert diff < 1e-12

    rot_dict = spinspin._rot_dict(dd, R)
    rot_dict_j = vjj._rot_dict_jax(dd_j, R_j)
    for k in dd:
        diff = np.max(np.abs(rot_dict[k] - np.asarray(rot_dict_j[k])))
        assert diff < 1e-12

    rot_dm = spinspin._rot_dm(dd, R)
    rot_dm_j = vjj._rot_dm_jax(dd_j, R_j)
    for k in dd:
        diff = np.max(np.abs(rot_dm[k] - np.asarray(rot_dm_j[k])))
        assert diff < 1e-12
