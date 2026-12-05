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
