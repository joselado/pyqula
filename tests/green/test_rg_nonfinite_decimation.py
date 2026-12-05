import warnings

import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula import algebra
from pyqula.greentk.rg import (green_renormalization_python,
                               green_renormalization_jit,
                               surface_dyson_residual, causality_violation)

# The pure-Python decimation stopped only when the decimated couplings
# fell below the threshold. On a lead whose decimation overflows the
# couplings become NaN, NaN < error is never true, and the loop ran
# forever; the numba twin raised only because its solve refuses a
# non-finite matrix. The lead is the topological Rashba wire of the
# notebook quantum_transport/04_noncollinear_nambu_basis, at the energy
# of its Zeeman map where the S-matrix route hung.
#
# Since 5 December 2026 a decimation whose couplings stop being finite
# stops there, and if its onsite matrices are still finite the Green's
# function built from them goes through the Dyson and causality check,
# as a converged one does. On this wire the onsite matrices had converged
# before the couplings blew up: the Green's function solves its Dyson
# equation to 2e-14 and differs from the one at delta=1e-8 by 8e-8.

E_HANG = 0.23164556962025312


def _wire():
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_rashba(0.6)
    h.add_zeeman(list(0.15*np.array([-0.6, 0., 0.8])))
    h.add_onsite(2.0)
    h.add_swave(0.1)
    return h


def _blocks(h):
    d = h.get_multihopping().get_dict()
    inter = [v for k, v in d.items()
             if tuple(int(x) for x in k) == (1, 0, 0)][0]
    return d[(0, 0, 0)], inter


@pytest.mark.parametrize("backend", [green_renormalization_python,
                                     green_renormalization_jit])
def test_a_diverging_decimation_is_judged_by_its_dyson_equation(backend):
    intra, inter = _blocks(_wire())
    intra, inter = algebra.todense(intra), algebra.todense(inter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the overflow on the way to NaN
        gb, gs = backend(intra, inter, energy=E_HANG, delta=1e-12)
    e = np.identity(intra.shape[0])*(E_HANG+1e-12j)
    assert surface_dyson_residual(gs, intra, inter, e) < 1e-10
    assert causality_violation(gs, 1.) < 1e-10
    assert causality_violation(gb, 1.) < 1e-10
    # the same Green's function as at a larger broadening, to order delta
    gb8, gs8 = backend(intra, inter, energy=E_HANG, delta=1e-8)
    assert np.max(np.abs(gs8-gs)) < 1e-6


@pytest.mark.parametrize("backend", [green_renormalization_python,
                                     green_renormalization_jit])
def test_a_truncated_diverging_decimation_still_raises(backend):
    intra, inter = _blocks(_wire())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="diverged"):
            backend(intra, inter, energy=E_HANG, delta=1e-12, nite=200)


def test_delta_zero_needs_a_threshold():
    intra, inter = np.array([[2.]]), np.array([[1.]]) # a band from 0 to 4
    for backend in (green_renormalization_python, green_renormalization_jit):
        with pytest.raises(ValueError, match="nonzero delta"):
            backend(intra, inter, energy=-1., delta=0.)
        gb, gs = backend(intra, inter, energy=-1., delta=0., error=1e-14)
        assert abs(gs[0, 0]-(-3.+np.sqrt(5.))/2.) < 1e-12 # exact, in the gap


def test_the_smatrix_escalates_its_broadening_instead_of_hanging():
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h1 = h.copy()
    h1.add_rashba(0.6)
    h1.add_zeeman([0.3, 0.2, 0.4])
    ht = heterostructures.build(h1, _wire())
    ht.scale_lc = 0.3
    ht.delta = 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = ht.didv(energy=E_HANG)
        gm = ht.didv(energy=E_HANG-1e-7)
        gp = ht.didv(energy=E_HANG+1e-7)
    assert np.isfinite(g) and 0. <= g <= 4.
    # the S-matrix used to escalate its broadening here, since the
    # decimation raised; the Green's function it now accepts gives a
    # conductance continuous across the energy, 0.40005993 between
    # 0.40005996 and 0.40005991, while the escalated one gave 0.4000585
    assert abs(g-(gm+gp)/2.) < 1e-6
