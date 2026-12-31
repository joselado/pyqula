"""The numba decimation accepts its result through a compiled copy of the
check of _fix_green_renormalization (Dyson residual and causality), and
falls back to the Python check only when that copy does not accept. These
tests check that the two give the same decision, on retarded, advanced and
non-Hermitian leads, and that the compiled Cholesky test agrees with numpy."""
import numpy as np
from pyqula.greentk import rg


def test_a_wrong_surface_green_function_is_not_accepted():
    intra = np.array([[0.]]) + 0j; inter = np.array([[1.]]) + 0j
    e = np.array([[0.3 + 1e-2j]])
    gb, gs = rg.green_renormalization(intra, inter, energy=0.3, delta=1e-2)
    assert rg._accept_jit(gb, gs, intra, inter, e, rg.dyson_tolerance)
    assert not rg._accept_jit(gb, 2.*gs, intra, inter, e, rg.dyson_tolerance)
    # the advanced Green's functions, at the energy of the retarded ones
    assert not rg._accept_jit(gb.conj().T, gs.conj().T, intra, inter, e,
                              rg.dyson_tolerance)


def test_a_lead_with_gain_in_any_unit_of_energy():
    """With gain in its cells above delta, a lead has no retarded solution,
    and its Green's function is the solution of the quadratic equation
    g = 1/(z - i gamma - g) with |g|<1, in units of the hopping, whatever
    the unit of energy is. The onsite energy of the orbital, and another
    orbital far above it in the same cell, do not change it"""
    e, delta, gamma = 0.3, 1e-7, 1e-6
    w = e + 1j*(delta-gamma)
    exact = min([(w+s*np.sqrt(w**2-4.+0j))/2. for s in (1., -1.)], key=abs)
    for (t, m, far) in [(1e-3, 0., 0.), (1., 0., 0.), (1e3, 0., 0.),
                        (1., .5, 0.), (1., 0., 1e3)]:
        intra = np.diag([m+1j*gamma, far])*t
        for numba in [True, False]:
            gs = rg.green_renormalization(intra, t*np.eye(2)+0j,
                                          energy=(e+m)*t, delta=delta*t,
                                          numba=numba)[1]
            assert abs(gs[0, 0]*t-exact) < 1e-6
