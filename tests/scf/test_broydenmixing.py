import numpy as np

from pyqula.scftk.broydenmixing import broyden_mixing_solve


def _sloshing_problem():
    """A 2-variable affine fixed-point map F(x) = x - A(x-x*) with a badly
    scaled A (eigenvalues 2.5 and 0.001), the textbook "charge sloshing"
    scenario the paper (arXiv:0801.3098) targets: no single fixed linear-
    mixing factor handles both channels -- mix=1 (plain fixed-point
    iteration) is unstable on the fast channel (Jacobian eigenvalue
    1-2.5=-1.5, |.|>1) and diverges, while any mix small enough to stabilize
    that channel makes the slow channel's convergence (Jacobian eigenvalue
    close to 1) impractically slow."""
    xstar = np.array([0.37, -1.2])
    A = np.diag([2.5, 0.001])

    def F(x):
        return x - A @ (x - xstar)

    x0 = xstar + np.array([1.0, 1.0])
    return F, x0, xstar


def test_broyden_mixing_converges_on_sloshing_problem():
    """The paper's core claim: robust multisecant Broyden mixing converges
    on a problem that defeats any single fixed linear-mixing factor, and
    does so in a small number of iterations (no per-channel tuning)."""
    F, x0, xstar = _sloshing_problem()
    x, ite, converged = broyden_mixing_solve(F, x0, maxiter=100, tol=1e-8)
    assert converged
    assert ite < 50
    assert np.max(np.abs(x - xstar)) < 1e-6


def test_broyden_mixing_converges_on_a_random_contraction():
    """F(x) = A x + b with a symmetric A of eigenvalues in [-0.5,0.5] is a
    contraction with one fixed point, so the solver must reach it. With the
    unpredicted step against the residual F(x)-x, the multisecant phase
    walked away from it and took 3000 evaluations without converging; along
    the residual it takes about 70 (bug audit 12, finding 49)."""
    rng = np.random.default_rng(0)
    n = 200
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = Q @ np.diag(rng.uniform(-0.5, 0.5, n)) @ Q.T
    b = rng.normal(size=n)
    xstar = np.linalg.solve(np.identity(n) - A, b)
    x, ite, converged = broyden_mixing_solve(lambda x: A @ x + b,
            np.zeros(n), maxiter=500, tol=1e-10)
    assert converged
    assert np.max(np.abs(x - xstar)) < 1e-8


def _count_dm_calls(monkeypatch):
    """Count density-matrix evaluations of the numpy SCF loop: get_dm, or
    at a filling the routine that gives the density matrix and the Fermi
    level from one diagonalization."""
    from pyqula.scftk import densitydensity as dd
    from pyqula import densitymatrix
    calls = [0]
    def counted(orig):
        def counting(*args, **kwargs):
            calls[0] += 1
            return orig(*args, **kwargs)
        return counting
    monkeypatch.setattr(dd, "get_dm", counted(dd.get_dm))
    monkeypatch.setattr(densitymatrix, "full_dm_accumulate_sparse_with_fermi",
            counted(densitymatrix.full_dm_accumulate_sparse_with_fermi))
    return calls


def _af_honeycomb_scf(**kwargs):
    from pyqula import geometry
    from pyqula.scftk.densitydensity import Vinteraction
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    return Vinteraction(h, U=3.0, filling=0.5, nk=6, mf="antiferro",
            load_mf=False, tol=1e-7, maxiter=3000, verbose=0, **kwargs)


def test_broyden_mixing_uses_mix_and_agrees_with_plain(monkeypatch):
    """solver="broyden_mixing" in the numpy engine takes mix= as the
    mixing factor of its linear warm-up (it used to be ignored): a
    different mix changes the number of density-matrix evaluations, and
    every run lands on the fixed point solver="plain" finds."""
    calls = _count_dm_calls(monkeypatch)
    ref = _af_honeycomb_scf(solver="plain", mix=0.8)
    results = dict()
    for mix in (0.1, 0.5):
        calls[0] = 0
        scf = _af_honeycomb_scf(solver="broyden_mixing", mix=mix)
        assert scf.converged
        assert abs(scf.total_energy-ref.total_energy) < 1e-6
        diff = max(np.max(np.abs(scf.mf[d]-ref.mf[d])) for d in ref.mf)
        assert diff < 1e-5
        results[mix] = calls[0]
    assert results[0.1] != results[0.5]
    assert results[0.5] < results[0.1] # 32 against 134 when measured


def test_broyden_mixing_reports_the_error_it_holds_to_the_tolerance():
    """Stopped at any iteration, the loop is converged exactly when the
    error it reports is below its tolerance"""
    from pyqula import geometry
    from pyqula.meanfield import Vinteraction
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    seen = set()
    for maxiter in range(22, 34, 2):
        scf = Vinteraction(h, U=3.0, filling=0.5, nk=4, mf="antiferro",
                tol=1e-2, maxiter=maxiter, solver="broyden_mixing", mix=0.8,
                verbose=0, check_convergence=False)
        assert scf.converged == (scf.residual < scf.tol)
        seen.add(scf.converged)
    assert seen == {True, False}
