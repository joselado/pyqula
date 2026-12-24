"""Optional numba-accelerated kernel for rrLU's dense pivoting loop.

Soft dependency: if numba isn't installed, ``HAVE_NUMBA`` is False and
``rrlu.py`` falls back to the pure-Python implementation (which stays the
tested reference -- this module exists purely to go faster when numba is
available, never to change behavior).

Scope, per the profiling-driven optimization pass this was built from: numba
can only accelerate the *pure-numeric* part of rank-revealing LU (the
argmax-scan + rank-1 update + row/col swaps within ``rrLU._optimize``). It
cannot touch anything that calls the user's arbitrary Python ``f`` (the
``_generic_batchevaluate`` loop, ``arrlu``'s lazy submatrix evaluation, etc.)
-- those stay pure Python by necessity.

The kernel below is a tie-break-faithful port of
``rrLU._optimize``/``_add_pivot``/``_swap_row``/``_swap_col``: it picks
bit-for-bit the same pivots as the Python path, also on exact ties. The
argmax of |A[k:, k:]| takes, among equal maxima, the smallest column and then
the smallest row (the first occurrence in a column-major scan with strict
``>``, as Julia's ``submatrixargmax`` and, correspondingly,
``pyqula.qutecipytk.matrix.rrlu.submatrixargmax``'s transposed ``np.argmax``).

pyqula-local change (finding 12 of future_development/bug_audit_9.md, not yet
upstream): the scan of the next pivot is fused
into the rank-1 update, in row-major order (the memory order of A) with the
explicit tie-break ``v > best or (v == best and j < best_j)``, which selects
the same entry as the column-major scan. The exact |a| (a hypot) is taken only
when the cheap |a|^2 is within a relative 1e-13 of the running maximum, or
when that maximum's square is not a normal finite number (underflow, overflow,
NaN) and cannot be trusted. Entries skipped by the gate are strictly smaller
than the running maximum, so the pivots do not change. This kernel was 42 to
56% of a qtci mean field before; it is about 4.7x faster.
"""
from __future__ import annotations

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


if HAVE_NUMBA:
    # the squared modulus is trusted to rank an entry against the running
    # maximum only when the maximum's square is in [_TINY2, _HUGE2], far from
    # underflow and overflow; _GATE is a margin far above the few ulp by which
    # |a|^2 and |b|^2 can differ when |a| == |b|
    _TINY2 = 1e-290
    _HUGE2 = 1e290
    _GATE = 1.0 - 1e-13

    @njit(cache=True, inline="always")
    def _scan_entry(a, i, j, best_val, best2, best_i, best_j):
        """Compare the entry a = A[i, j] against the running maximum, scanned in
        row-major order with the column-major tie-break"""
        v2 = a.real * a.real + a.imag * a.imag
        if v2 >= best2 * _GATE or not (_TINY2 <= best2 <= _HUGE2) or v2 != v2:
            v = abs(a)
            if v > best_val or (v == best_val and j < best_j):
                return v, v2, i, j
        return best_val, best2, best_i, best_j

    # error_model="numpy": plain IEEE division instead of a per-element zero check that
    # raises ZeroDivisionError; zero pivots are handled explicitly below.
    @njit(cache=True, error_model="numpy")
    def _rrlu_pivot_kernel(A, rowperm, colperm, npivot, maxrank, reltol, abstol, leftorthogonal, error):
        # `error` is passed in (rather than reset to 0.0 here) so that, when the while
        # loop body never runs (e.g. maxrank <= npivot on entry), this kernel leaves it
        # unchanged -- matching both the pure-Python fallback (which only ever assigns
        # self.error inside the loop body) and the Julia reference (same: lu.error keeps
        # whatever value it had before _optimizerrlu! if the loop doesn't execute).
        maxerror = 0.0
        nrows, ncols = A.shape

        # argmax(|A[k:, k:]|) of the first pivot; the later ones are found
        # inside the rank-1 update below
        k = npivot
        best_val, best2, best_i, best_j = -1.0, -1.0, k, k
        for i in range(k, nrows):
            for j in range(k, ncols):
                best_val, best2, best_i, best_j = _scan_entry(
                    A[i, j], i, j, best_val, best2, best_i, best_j)

        while npivot < maxrank:
            k = npivot

            error = abs(A[best_i, best_j])
            if (error < reltol * maxerror or error < abstol or error == 0) and npivot > 0:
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
            if pivotval == 0:
                # Only for the first pivot of an all-zero matrix: nothing to eliminate.
                break
            if leftorthogonal:
                for i in range(k + 1, nrows):
                    A[i, k] = A[i, k] / pivotval
            else:
                for j in range(k + 1, ncols):
                    A[k, j] = A[k, j] / pivotval

            # rank-1 update of A[k+1:, k+1:], fused with the argmax of the
            # updated entries, which is the next pivot
            best_val, best2, best_i, best_j = -1.0, -1.0, k + 1, k + 1
            for i in range(k + 1, nrows):
                xi = A[i, k]
                for j in range(k + 1, ncols):
                    a = A[i, j] - xi * A[k, j]
                    A[i, j] = a
                    best_val, best2, best_i, best_j = _scan_entry(
                        a, i, j, best_val, best2, best_i, best_j)

        return npivot, error, maxerror
else:
    _rrlu_pivot_kernel = None
