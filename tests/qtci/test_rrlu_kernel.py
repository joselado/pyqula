"""The fused numba kernel of rrLU picks the same pivots as a plain scan.

The kernel of qutecipytk/matrix/_numba_kernels.py fuses the argmax of the next
pivot into the rank-1 update, scans in row-major order and takes the exact |a|
only near the running maximum (finding 12 of future_development/bug_audit_9.md).
Here it is compared, bit for bit, with the straightforward kernel it replaced
(a column-major scan of |a| over the trailing submatrix at every step, written
again below), on matrices with exact ties of |a_ij|, entries whose square
underflows or overflows, inf and NaN; and its pivots are compared with the
pure-Python path of rrLU on matrices with exact ties.
"""
import numpy as np
import pytest

numba = pytest.importorskip("numba")

from pyqula.qutecipytk.matrix import rrlu
from pyqula.qutecipytk.matrix._numba_kernels import _rrlu_pivot_kernel


@numba.njit(cache=False)
def _reference_kernel(A, rowperm, colperm, npivot, maxrank, reltol, abstol,
                      leftorthogonal, error):
    """the kernel before the fusion: a full column-major scan of |a| per pivot,
    strict >, so a tie goes to the smallest column and then the smallest row"""
    maxerror = 0.0
    nrows, ncols = A.shape
    while npivot < maxrank:
        k = npivot
        best_val = -1.0
        best_i = k
        best_j = k
        for j in range(k, ncols):
            for i in range(k, nrows):
                v = abs(A[i, j])
                if v > best_val:
                    best_val = v
                    best_i = i
                    best_j = j
        error = abs(A[best_i, best_j])
        if (error < reltol * maxerror or error < abstol) and npivot > 0:
            break
        if error > maxerror:
            maxerror = error
        if best_i != k:
            for col in range(ncols):
                tmp = A[k, col]
                A[k, col] = A[best_i, col]
                A[best_i, col] = tmp
            tmp_p = rowperm[k]
            rowperm[k] = rowperm[best_i]
            rowperm[best_i] = tmp_p
        if best_j != k:
            for row in range(nrows):
                tmp = A[row, k]
                A[row, k] = A[row, best_j]
                A[row, best_j] = tmp
            tmp_p = colperm[k]
            colperm[k] = colperm[best_j]
            colperm[best_j] = tmp_p
        npivot += 1
        pivotval = A[k, k]
        if leftorthogonal:
            for i in range(k + 1, nrows):
                A[i, k] = A[i, k] / pivotval
        else:
            for j in range(k + 1, ncols):
                A[k, j] = A[k, j] / pivotval
        for i in range(k + 1, nrows):
            xi = A[i, k]
            for j in range(k + 1, ncols):
                A[i, j] = A[i, j] - xi * A[k, j]
    return npivot, error, maxerror


def _run(kernel, A, maxrank, abstol, leftorthogonal):
    A = A.copy()
    rp = np.arange(A.shape[0])
    cp = np.arange(A.shape[1])
    maxrank = min(maxrank, *A.shape)
    with np.errstate(all="ignore"):
        out = kernel(A, rp, cp, 0, maxrank, 1e-14, abstol, leftorthogonal, np.nan)
    return out, A, rp, cp


def _same_number(x, y):
    return x == y or (x != x and y != y)


# entry values that make exact ties, near ties at one ulp, squares that
# underflow (1e-160) or overflow (1e200), the boundary of the overflow of the
# square (1.34e154), subnormals, and inf and NaN
_VALUES = [
    [1., -1.], [1., -1., 0.], [1e-160, -1e-160, 2e-160],
    [1e200, -1e200, 1.5e200], [1e154, 1.4e154, 1.3e154, -1.4e154],
    [1e-30, 1e30, 1.], [5e-324, 1e-310, 2.2e-308],
    [1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)],
    [1., np.inf, -np.inf, np.nan], [1e-146, 1e-145, 1e-154, 1e-155],
]


def _edge_matrices(rng):
    for trial in range(200):
        n, m = rng.integers(1, 10, size=2)
        vals = np.array(_VALUES[trial % len(_VALUES)])
        A = rng.choice(vals, size=(n, m))
        if trial % 3 == 1: # complex, independent real and imaginary parts
            with np.errstate(all="ignore"):
                A = A + 1j*rng.choice(vals, size=(n, m))
        elif trial % 3 == 2: # complex, the same modulus with four phases
            with np.errstate(all="ignore"):
                A = A*rng.choice([1, -1, 1j, -1j], size=(n, m))
        yield np.ascontiguousarray(A)


def test_fused_kernel_is_bitwise_the_reference_scan():
    rng = np.random.default_rng(1)
    for A in _edge_matrices(rng):
        n = min(A.shape)
        for leftorthogonal in (True, False):
            for maxrank, abstol in ((n, 0.0), (max(1, n//2), 0.0), (n, 0.5)):
                o1, A1, r1, c1 = _run(_reference_kernel, A, maxrank, abstol, leftorthogonal)
                o2, A2, r2, c2 = _run(_rrlu_pivot_kernel, A, maxrank, abstol, leftorthogonal)
                assert o1[0] == o2[0] # the number of pivots
                assert _same_number(o1[1], o2[1]) # the last pivot error
                assert _same_number(o1[2], o2[2])
                assert np.array_equal(r1, r2) and np.array_equal(c1, c2)
                assert np.array_equal(A1, A2, equal_nan=True)


def test_fused_kernel_on_random_low_rank_matrices():
    """matrices of the kind rrLU sees in a qtci mean field: low rank, with
    rounding noise below the rank, real and complex, both shapes"""
    rng = np.random.default_rng(2)
    for (n, m, r) in ((60, 45, 20), (45, 60, 20), (80, 80, 50)):
        for cplx in (False, True):
            X = rng.normal(size=(n, r)); Y = rng.normal(size=(r, m))
            if cplx:
                X = X + 1j*rng.normal(size=(n, r))
                Y = Y + 1j*rng.normal(size=(r, m))
            A = np.ascontiguousarray(X @ Y)
            for leftorthogonal in (True, False):
                o1, A1, r1, c1 = _run(_reference_kernel, A, n, 0.0, leftorthogonal)
                o2, A2, r2, c2 = _run(_rrlu_pivot_kernel, A, n, 0.0, leftorthogonal)
                assert o1[0] == o2[0] and o1[1] == o2[1]
                assert np.array_equal(r1, r2) and np.array_equal(c1, c2)
                assert np.array_equal(A1, A2)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_numba_and_python_rrlu_pick_the_same_tied_pivots(dtype):
    """the pure-Python path of rrLU (np.argmax of the transposed submatrix)
    against the numba kernel, on matrices of small integers, full of exact ties
    and exact in floating point at every step"""
    rng = np.random.default_rng(3)
    for trial in range(60):
        n, m = rng.integers(2, 9, size=2)
        A = rng.choice([-2., -1., 0., 1., 2.], size=(n, m)).astype(dtype)
        if dtype == np.complex128:
            A = A*rng.choice([1, 1j], size=(n, m))
        fast = rrlu.rrLU.from_matrix(A)
        fast._optimize(np.ascontiguousarray(A.copy()))
        slow = rrlu.rrLU.from_matrix(A)
        slow._optimize(np.asfortranarray(A.copy())) # not C-contiguous: Python path
        assert fast.npivot == slow.npivot
        assert fast.rowindices() == slow.rowindices()
        assert fast.colindices() == slow.colindices()
