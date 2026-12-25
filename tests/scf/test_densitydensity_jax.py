import numpy as np
import pytest

jax = pytest.importorskip("jax")

from pyqula import geometry
from pyqula.meanfield import Vinteraction
from pyqula.scftk.convergence import MeanFieldConvergenceError
from testutils import SCF_MAXERROR


def _antiferromagnet_in_a_field(h0, field=.4):
    """h0 with a uniform field, and a staggered guess across it. The Hubbard
    antiferromagnet in a field puts its staggered moment across the field and
    tilts it, and the energy does not depend on its angle around the field.
    The guess fixes that angle, so every loop goes to the same state. A
    staggered guess along the field keeps the rotation around it, so it leads
    to an unstable state, 0.04 higher in energy, and only rounding takes a
    loop away from it, to any angle"""
    v = np.random.default_rng(0).random(3) - .5  # direction of the field
    w = np.cross(v, [0., 0., 1.])  # across it
    v, w = [2 * x / np.sqrt(x.dot(x)) for x in (v, w)]
    h1 = h0.copy()
    h1.add_exchange(field * v)
    mf = h1.copy()
    mf.add_exchange([w, -w])  # initial guess
    return h1, mf


def test_densitydensity_jax_fixed_point_matches_numpy_engine():
    """With the same starting mean field, same mixing, and same smearing
    temperature, the jax fixed-point engine (solver="fixed_point") runs the
    same linear-mixing math as the numpy engine, so both must converge to
    the same total energy and mean field. mix=0.8 is used because at very
    tight tolerance plain linear mixing is slow (matching the numpy engine's
    own behaviour: e.g. the default mix=0.1 needs O(1e3) iterations to reach
    1e-8 on this system) - a larger mix converges both engines in a handful
    of iterations without changing which physics is being solved."""
    g = geometry.bichain()
    h0 = g.get_hamiltonian()
    T = 1e-4  # match explicitly: the numpy engine defaults to T=1e-7
    h1, mf0 = _antiferromagnet_in_a_field(h0)

    scf_old = Vinteraction(h1.copy(), nk=20, U=2., mf=mf0.copy(),
            tol=1e-6, mix=0.8, T=T, verbose=0)
    scf_new = Vinteraction(h1.copy(), nk=20, U=2., mf=mf0.copy(),
            tol=1e-6, mix=0.8, T=T, verbose=0,
            use_jax=True, solver="fixed_point")

    assert scf_old.converged and scf_new.converged
    assert abs(scf_old.total_energy - scf_new.total_energy) < 1e-4
    diff = np.abs(scf_old.mf[(0, 0, 0)] - scf_new.mf[(0, 0, 0)])
    assert np.max(diff) < 1e-3


def test_densitydensity_jax_newton_handles_filling():
    """solver="newton" also supports a target filling: mu is resolved
    *inside* the jax trace each step as the midpoint between the N-th and
    (N+1)-th eigenvalue of the sorted spectrum (via jnp.sort), rather than
    with a numpy root-find outside the trace - so it must converge to the
    same physics as the numpy engine for the same filling target, from the
    same random guess.

    The dimer is at U=3. It was at U=2, which is exactly the critical
    interaction of the mean-field antiferromagnet of the dimer: there the
    ground state is the paramagnet with E=-1, the antiferromagnetic
    direction is marginal, and the numpy engine creeps along it (3e-5 from
    convergence after 1000 iterations, 21 s with no cap). At U=3 the dimer
    is a mean-field antiferromagnet with E=-2/3, and both engines reach it
    from the random guess, the numpy one in about a second."""
    g = geometry.dimer()
    h = g.get_hamiltonian()
    U = 3.0
    rng = np.random.default_rng(3)
    n = h.intra.shape[0]
    m = rng.random((n, n)) - 0.5 + 1j * (rng.random((n, n)) - 0.5)
    m = m + m.T.conjugate()
    mf0 = {(0, 0, 0): m}

    scf_old = Vinteraction(h.copy(), filling=0.5, U=U,
            mf={k: v.copy() for k, v in mf0.items()},
            tol=1e-6, verbose=0)
    scf_newton = Vinteraction(h.copy(), filling=0.5, U=U,
            mf={k: v.copy() for k, v in mf0.items()},
            tol=1e-7, verbose=0, use_jax=True, solver="newton")

    assert scf_old.converged and scf_newton.converged
    assert abs(scf_old.total_energy - scf_newton.total_energy) < 1e-4
    assert abs(scf_newton.total_energy + 2./3.) < 1e-6


def test_densitydensity_jax_documents_unsupported_configurations():
    """Configurations intentionally not carried over to the jax engine must
    fail loudly (NotImplementedError), never silently ignore the request."""
    g = geometry.dimer()
    h = g.get_hamiltonian()
    with pytest.raises(NotImplementedError):
        Vinteraction(h.copy(), filling=0.5, U=2.0, mf="random",
                use_jax=True, solver="newton",
                constraints=["no_charge"])  # newton can't run callback_mf
    h_nambu = h.copy()
    h_nambu.turn_nambu()
    with pytest.raises(NotImplementedError):
        Vinteraction(h_nambu, fermi=0.0, U=2.0, use_jax=True)  # no BdG support yet


@pytest.mark.parametrize("solver", ["newton"])
@pytest.mark.parametrize("n_occ", [2])
def test_densitydensity_jax_filling_holds_the_requested_electron_count(solver,
        n_occ):
    """With a filling target the density matrix must hold exactly the
    requested number of electrons, Tr dm(0,0,0)/n = filling. On the bare
    honeycomb lattice with nk=6 the second level is a six-fold star of
    k-points, so filling=2/72 puts the cut inside it. mu used to be the
    midpoint of the two levels either side of the cut, which lands on the
    level and half-fills all six, giving twice the requested count. The
    numpy engine inverts the finite-T count, and so must this one."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    filling = n_occ / 72
    mf0 = {(0, 0, 0): np.zeros((2, 2), dtype=complex)}
    scf = Vinteraction(h.copy(), V1=1e-10, nk=6, filling=filling, mf=mf0,
            tol=1e-12, maxiter=3, T=1e-4, use_jax=True, solver=solver,
            check_convergence=False)
    count = np.trace(scf.dm[(0, 0, 0)]).real / 2
    assert abs(count - filling) < 1e-8


def test_mu_for_filling_derivative_matches_finite_differences():
    """mu_for_filling solves the count inside the jax trace, and its
    derivative is what Newton's Jacobian sees. Check it against central
    finite differences on a spectrum where the cut falls in a multiplet
    (the count branch) and on a gapped one (the midpoint branch)."""
    from pyqula.scftk.densitydensity_jax import mu_for_filling
    import jax.numpy as jnp
    rng = np.random.default_rng(3)
    T = 1e-2
    degenerate = np.array([-1., 0., 0., 0., 0.003, 1., 2.])
    gapped = np.array([-1., -0.8, 0.5, 1., 2.])
    for es, n_occ in [(degenerate, 3), (gapped, 2)]:
        es = jnp.asarray(es)
        de = jnp.asarray(rng.random(es.shape) - 0.5)
        mu = lambda t: mu_for_filling(es + t * de, n_occ, T)
        _, dmu = jax.jvp(mu, (0.,), (1.,))
        eps = 1e-6
        fd = (mu(eps) - mu(-eps)) / (2 * eps)
        assert abs(float(dmu) - float(fd)) < 1e-6
        # and the count itself is right
        count = jnp.sum(jax.nn.sigmoid(-(es - mu(0.)) / T))
        assert abs(float(count) - n_occ) < 1e-9


@pytest.mark.parametrize("target", [dict(fermi=0.5)])
def test_densitydensity_jax_returned_hamiltonian_matches_numpy_engine(target):
    """The same public call with use_jax=False and use_jax=True must return
    the same Hamiltonian and total energy. The numpy engine returns h
    measured from the Fermi level (shifted by -mu, or by -fermi with .fermi
    set for a filling target); the jax engine used to return it unshifted
    and summed the unshifted eigenvalues, so at a fixed nonzero mu its
    total energy was off by mu*N. A spinless CDW on a two-site chain, which
    is gapped, so both engines put the Fermi level at the same place."""
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    mf = {(0, 0, 0): np.diag([0.5, -0.5]).astype(complex)}
    k = [0.13, 0., 0.]
    out = []
    for extra in [dict(mix=0.5), dict(use_jax=True, solver="newton")]:
        hh, e = h.get_mean_field_hamiltonian(V1=3., nk=10, T=1e-4,
                tol=1e-10, mf=mf, return_total_energy=True,
                **target, **extra)
        out.append((hh, np.linalg.eigvalsh(hh.get_hk_gen()(k)), e))
    (h_np, b_np, e_np), (h_jax, b_jax, e_jax) = out
    assert np.max(np.abs(b_np - b_jax)) < 1e-7
    assert abs(e_np - e_jax) < 1e-7
    assert hasattr(h_np, "fermi") == hasattr(h_jax, "fermi")
    if "filling" in target:
        assert abs(h_np.fermi - h_jax.fermi) < 1e-7


def test_jax_total_energy_with_part_of_the_decoupling_off():
    """With compute_dd=False the loop keeps only the Fock term, and the
    total energy subtracts the double counting of that term only. The jax
    engine once subtracted the double counting of the full decoupling, so
    it differed from the numpy engine by the Hartree energy (about 7 on
    this chain); the two engines agree when both take it from the mean
    field the loop used"""
    pytest.importorskip("jax")
    from pyqula import meanfield
    g = geometry.chain().get_supercell(6)
    g.set_finite()
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(lambda r: 0.1*np.cos(1.3*r[0]))
    e = [meanfield.Vinteraction(h, U=2.0, V1=0.8, filling=0.5, nk=1,
            mf="ferro", use_jax=jax, tol=1e-10, compute_dd=False).total_energy
         for jax in (False, True)]
    assert abs(e[0] - e[1]) < 1e-8


def test_constrained_loop_reports_the_residual_it_stopped_at():
    """A chain in an exchange field held without magnetism: the field of
    one more step has a magnetic part of the size of the exchange field,
    which the constraint removes, so scf.residual of a converged loop is
    below tol only when it is taken after the constraint. The state is the
    one of the numpy engine"""
    h = geometry.chain(4).get_hamiltonian()
    h.add_exchange([0., 0., .4])
    kw = dict(U=2., V1=.5, nk=4, mf="ferro", T=1e-4, tol=1e-6, verbose=0,
            constraints=["no_magnetism"])
    scf = Vinteraction(h.copy(), use_jax=True, solver="fixed_point", **kw)
    assert scf.converged and scf.residual < 1e-6
    assert abs(scf.total_energy - Vinteraction(h, **kw).total_energy) < 1e-5


@pytest.mark.parametrize("engine", ["Vinteraction", "VJinteraction"])
def test_load_mf_starts_from_the_stored_mean_field(engine):
    """Without a field the direction of the moment is free, so it is the one
    of the initial guess. A jax loop started with load_mf=True from the
    MF.pkl of a numpy loop with a tilted moment gives this same tilted state,
    which a random guess has no reason to find"""
    from pyqula import meanfield
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    axis = np.array([0.48, 0.6, 0.64])
    guess = h.copy()*0.
    guess.add_exchange([1.5*axis, -1.5*axis])
    kw = dict(U=5., filling=0.5, nk=4, T=1e-2, verbose=0)
    ref = meanfield.Vinteraction(h, mf=guess.get_multihopping().get_dict(),
            tol=1e-9, write=True, **kw)
    scf = getattr(meanfield, engine)(h, load_mf=True, use_jax=True,
            tol=1e-6, **kw)
    m = scf.hamiltonian.get_magnetization(nk=4)
    assert np.linalg.norm(m[0]) > 0.5 # an ordered state
    assert np.allclose(np.cross(m[0], axis), 0., atol=1e-5)
    assert np.allclose(m, ref.hamiltonian.get_magnetization(nk=4), atol=1e-5)


@pytest.mark.parametrize("solver", ["fixed_point", "newton_krylov"])
def test_a_residual_that_is_not_a_number_is_not_converged(solver):
    """An onsite energy that is NaN makes the density matrix, and so the
    residual, NaN. No tolerance is met then, also with a mean field of
    thousands of entries, as for this chain of 60 sites"""
    h = geometry.chain().get_supercell(60).get_hamiltonian(has_spin=False)
    onsite = np.zeros(60)
    onsite[0] = np.nan
    h.add_onsite(onsite)
    with pytest.raises(MeanFieldConvergenceError):
        Vinteraction(h, V1=1., nk=2, filling=.5, T=1e-2, use_jax=True,
                mf={(0, 0, 0): np.zeros((60, 60))}, solver=solver,
                maxiter=3, verbose=0)


@pytest.mark.parametrize("engine", [dict(),
        dict(use_jax=True, solver="broyden_mixing")])
def test_a_guess_that_is_not_hermitian_reaches_the_same_state(engine):
    """The antiferromagnet of the honeycomb Hubbard model does not depend on
    the guess. One written in a single triangle of the matrix leads to it
    too, and the mean-field Hamiltonian is Hermitian to rounding"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    def solve(mf, **kwargs):
        return h.get_mean_field_hamiltonian(U=3., filling=.5, nk=6, mf=mf,
                **kwargs)
    m = np.random.default_rng(0).random((4, 4)) - .5
    ref, hs = solve("antiferro"), solve(m, **engine)
    k = [[.1, .2, 0.]]
    e0, e = [x.get_bands(kpath=k, write=False)[1] for x in (ref, hs)]
    assert np.allclose(e, e0, rtol=0, atol=2e-5)
    d = hs.get_hopping_dict()
    for r in d:
        assert np.allclose(d[r], d[tuple(-x for x in r)].conj().T,
                rtol=0, atol=1e-12)


def test_the_seed_of_numpy_fixes_the_charge_order():
    """The two charge orders of the spinless honeycomb lattice with V1 have
    the same energy, so the random guess decides between them. With
    np.random.seed() before the loop the state is the same one"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    out = []
    for i in range(2):
        np.random.seed(3)
        hs = h.get_mean_field_hamiltonian(V1=3., filling=0.5, nk=6, tol=1e-3,
                                          use_jax=True)
        out.append(np.diag(np.array(hs.intra)).real)
    assert abs(out[0][0] - out[0][1]) > 0.5  # a charge order
    assert np.max(np.abs(out[0] - out[1])) < 1e-10
