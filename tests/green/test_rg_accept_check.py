"""The numba decimation accepts its result through a compiled copy of the
check of _fix_green_renormalization (Dyson residual and causality), and
falls back to the Python check only when that copy does not accept. These
tests check that the two give the same decision, on retarded, advanced and
non-Hermitian leads, and that the compiled Cholesky test agrees with numpy."""
import numpy as np
import pytest
from pyqula.greentk import rg


def _leads():
    rng = np.random.default_rng(11)
    for n in [1, 2, 3, 5, 8]:
        for rep in range(3):
            m = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
            intra = (m + m.conj().T)/2
            if rep == 2: intra = intra + 0.05j*np.identity(n) # not Hermitian
            inter = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
            yield intra, inter
    sx = np.array([[0, 1], [1, 0]]); sz = np.array([[1, 0], [0, -1]])
    yield 0.5*(np.cos(0.7)*sz + np.sin(0.7)*sx) + 0j, np.identity(2) + 0j
    yield np.zeros((2, 2)) + 0j, np.array([[1., 0.3], [0.3, 1.]]) + 0j


def _python_accepts(gb, gs, intra, inter, e, delta):
    res = rg.surface_dyson_residual(gs, intra, inter, e)
    sign = rg._causal_sign(intra, delta)
    return bool(res < rg.dyson_tolerance and (sign == 0. or
            (rg.causality_ok(gs, sign) and rg.causality_ok(gb, sign))))


@pytest.mark.parametrize("delta", [1e-2, 1e-6, 1e-12, -1e-4])
def test_the_compiled_check_takes_the_decision_of_the_python_one(delta):
    n = 0
    for (intra, inter) in _leads():
        for E in [-2., -0.5, 0., 0.37, 1.9]:
            truncate, nite, error = rg.decimation_limits(delta)
            e = np.identity(intra.shape[0], dtype=np.complex128)*(E + 1j*delta)
            gb, gs, ite, status = rg.green_renormalization_jit_core(
                    intra, inter, e, nite, error, truncate)
            if status != 0: continue
            py = _python_accepts(gb, gs, intra, inter, e, delta)
            jt = rg._accept_jit(gb, gs, intra, inter, e, rg.dyson_tolerance)
            assert py == jt
            n += 1
    assert n > 50


def test_a_wrong_surface_green_function_is_not_accepted():
    intra = np.array([[0.]]) + 0j; inter = np.array([[1.]]) + 0j
    e = np.array([[0.3 + 1e-2j]])
    gb, gs = rg.green_renormalization(intra, inter, energy=0.3, delta=1e-2)
    assert rg._accept_jit(gb, gs, intra, inter, e, rg.dyson_tolerance)
    assert not rg._accept_jit(gb, 2.*gs, intra, inter, e, rg.dyson_tolerance)
    # the advanced Green's functions, at the energy of the retarded ones
    assert not rg._accept_jit(gb.conj().T, gs.conj().T, intra, inter, e,
                              rg.dyson_tolerance)


def test_the_compiled_cholesky_test_agrees_with_numpy():
    rng = np.random.default_rng(2)
    for n in [1, 2, 4, 7]:
        for shift in [-1., -0.1, 0., 0.1, 1.]:
            m = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
            h = (m + m.conj().T)/2 + shift*n*np.identity(n)
            try:
                np.linalg.cholesky(h); ok = True
            except np.linalg.LinAlgError: ok = False
            assert rg._positive_definite(h) == ok
