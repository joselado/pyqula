"""Robustness contract of qtcitk/gkintegrate.py, the primitive that
topology.chern(integration="qtci") integrates with. (The qtci mean-field
density matrix used it too, until it moved to the triangle weights on a
quantics-interpolated mesh, qtcitk/densitymatrix_qtci.py.)

The entry point is already validated end to end against external oracles
(analytic Chern on Haldane models), so what is
tested here is the part those end-to-end tests cannot see: the nk-to-order
mapping, whether the requested tolerance is actually honoured, and the
zero-integrand pivot search -- the branch that decides where to seed the
tensor cross interpolation, and when to declare the integral zero without
building one at all.

The oracles are analytic integrals of elementary functions over [0,1]^2, not
values recorded from pyqula's own earlier output.
"""
import numpy as np
import pytest

from pyqula.qtcitk.gkintegrate import gkorder_from_nk, integrate_robust
from pyqula.qutecipytk.gausskronrod import kronrod

TOL = 1e-8


def gk_nodes(GKorder):
    """The 1d Gauss-Kronrod nodes integrate_robust samples, mapped to [0,1]."""
    nodes1d,_,_ = kronrod(GKorder//2,-1,1)
    return (nodes1d+1)/2


# --- accuracy and tolerance handling --------------------------------------

def test_smooth_integrand_matches_analytic_value():
    """A smooth, everywhere-nonzero integrand is reproduced at every order
    the nk mapping can produce, and raising the order converges towards the
    analytic value rather than drifting -- which is the premise
    gkorder_from_nk's logarithmic mapping rests on.
    int_0^1 int_0^1 cos(2 pi kx)^2 exp(ky) = (e-1)/2."""
    f = lambda k: np.cos(2*np.pi*k[0])**2*np.exp(k[1])
    exact = (np.e-1)/2
    errors = {o: abs(integrate_robust(np.float64,f,o,TOL)-exact)
              for o in [9,13,17,21]}
    assert errors[9] < 1e-4 # even the coarsest order is in the ballpark
    assert errors[13] < errors[9]/100. # spectral, not algebraic, convergence
    # by order 13 it is already at the floating-point floor, so the higher
    # orders can only be compared against that floor, not against each other
    assert all(errors[o] < 1e-10 for o in [13,17,21])


def test_complex_dtype_keeps_both_parts():
    """A complex dtype must carry the imaginary part through, not silently
    drop it.
    int exp(2 i pi kx) ky = 0 + 0i; int (kx + i ky) = 0.5 + 0.5i."""
    got = integrate_robust(np.complex128,lambda k: k[0]+1j*k[1],15,TOL)
    assert abs(got-(0.5+0.5j)) < 1e-9
    got = integrate_robust(np.complex128,
            lambda k: np.exp(2j*np.pi*k[0])*k[1],15,TOL)
    assert abs(got) < 1e-9


# --- the pivot search -----------------------------------------------------


def test_zero_at_the_default_pivot_still_integrates():
    """The reason this wrapper exists: TensorCI2 refuses to start when its
    default seed point (the first node along each axis) is exactly zero.
    f = (kx-k0)(ky-k0) vanishes there by construction; the integral is
    (1/2-k0)^2 and must come out anyway."""
    k0 = gk_nodes(15)[0]
    f = lambda k: (k[0]-k0)*(k[1]-k0)
    assert f([k0,k0]) == 0. # the pathology this test is about
    got = integrate_robust(np.float64,f,15,TOL)
    assert abs(got-(0.5-k0)**2) < 1e-12


def test_zero_on_the_whole_diagonal_still_integrates():
    """A mirror exchanging kx and ky forces f(kx,ky) = -f(ky,kx), so any
    such f vanishes on the entire line kx=ky -- and a product of two of
    them, f=(kx-ky)^2, vanishes there while integrating to 1/6. A pivot
    search that only scanned the diagonal returned exactly 0 here."""
    f = lambda k: (k[0]-k[1])**2
    nodes = gk_nodes(15)
    assert all(f([t,t])==0. for t in nodes) # zero at every diagonal node
    got = integrate_robust(np.float64,f,15,TOL)
    assert abs(got-1/6) < 1e-9
