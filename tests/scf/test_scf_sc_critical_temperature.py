import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import geometry

U = -0.6
FRACTIONS = (0.25, 0.4, 0.75) # T/Delta(0)


def _gap(T, nk):
    """Superconducting gap of an attractive-Hubbard Nambu chain"""
    np.random.seed(0) # the random guess, the same at every call
    g = geometry.chain()
    h = g.get_hamiltonian()
    h.turn_nambu()
    # write=False: no MF.pkl, so every temperature starts from the random
    # guess and not from the state converged at the previous one
    h = h.get_mean_field_hamiltonian(U=U, nk=nk, T=T, mf="random",
                                     tol=1e-8, maxiter=20000, write=False)
    return h.get_gap() / 2.


def _curve(nk):
    """Delta(0) and the gap at the temperatures of FRACTIONS"""
    d0 = _gap(0., nk)
    return d0, np.array([_gap(f*d0, nk) for f in FRACTIONS])


def _gap_equation(T, nk):
    """The BCS gap equation of the half-filled chain on the same mesh,
    1 = |U| (1/nk) sum_k tanh(E_k/2T)/(2 E_k), E_k = sqrt(eps_k^2 + D^2):
    the Hartree term is uniform and is absorbed by the chemical potential.
    Returns the gap D, zero above Tc"""
    eps = -2.*np.cos(2.*np.pi*np.arange(nk)/nk)
    def rhs(D):
        E = np.sqrt(eps**2 + D**2)
        th = np.ones_like(E) if T == 0. else np.tanh(E/(2.*T))
        return abs(U)*np.mean(th/(2.*E)) - 1.
    if rhs(1e-12) < 0.: return 0.
    return brentq(rhs, 1e-12, 5.)


@pytest.mark.slow
def test_sc_gap_vs_temperature_solves_the_gap_equation_on_every_mesh(
        tmp_path, monkeypatch):
    """Delta(0) itself is NOT a property of the superconducting state here:
    on a 1d chain it is a k-mesh artifact, 0.0390 at nk=20 and 0.0055 at
    nk=200 -- a factor of 7 -- so pinning it (which this test used to do)
    records the discretization, not the physics.

    The self-consistent gap must solve the BCS gap equation on the same
    mesh, at T=0 and at every temperature, and the shape of Delta(T) in
    reduced units T/Delta(0) does not depend on the mesh. The gap equation
    gives Tc = 0.5002, 0.5002 and 0.5004 Delta(0) at nk = 20, 60, 200, and
    reduced gaps of 0.9575 at T = Delta(0)/4 (flat as T -> 0: an order
    parameter that fell linearly to zero at Tc would have lost half of it)
    and 0.711 at T = 0.4 Delta(0) on all three meshes. The reason is that
    every one of these meshes holds two k-points exactly at the Fermi
    level, and their term dominates the gap equation: it gives
    Delta(T) = Delta(0) tanh(Delta(T)/2T), so r = tanh(r Delta(0)/2T),
    which has these two values and Tc = Delta(0)/2. This is the shape of
    a two-level gap equation, not of the flat-density BCS one, whose
    Delta(0)/Tc is 1.764.

    Before 30 November 2026 the test asserted a gap of more than 0.05
    Delta(0) at T = Delta(0)/2. That is 0.03% below Tc, where the gap
    equation gives 0.031 (nk=20) and 0.037 (nk=60): the 0.078 and 0.109
    measured then were early stops of the loop, which slows down
    critically there, at a tolerance per matrix entry. With the per-site
    check the loop went on to 0.040 and the bound failed."""
    monkeypatch.chdir(tmp_path)
    d0_coarse, gs_coarse = _curve(20)
    d0_fine, gs_fine = _curve(60)
    # the premise: the absolute gap really does depend on the mesh
    assert d0_coarse > 2.*d0_fine, (d0_coarse, d0_fine)
    for (nk, d0, gs) in [(20, d0_coarse, gs_coarse), (60, d0_fine, gs_fine)]:
        assert abs(d0 - _gap_equation(0., nk)) < 1e-6*d0
        for (f, gap) in zip(FRACTIONS, gs):
            assert abs(gap - _gap_equation(f*d0, nk)) < 1e-4*d0, (nk, f, gap)
        r = gs/d0 # the gap in reduced units
        assert r[0] > 0.95  # flat as T -> 0
        assert r[2] < 1e-3  # gone by 3*Delta(0)/4, above Tc
    # and the reduced curve itself does not move with the mesh
    assert np.max(np.abs(gs_coarse/d0_coarse - gs_fine/d0_fine)[:2]) < 1e-3
