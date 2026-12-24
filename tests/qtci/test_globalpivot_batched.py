"""The global pivot finder of TCI2 with environments and batched f calls.

DefaultGlobalPivotFinder (qutecipytk/globalpivot.py) takes the values of the
tensor train along its scan from left and right environments of the starting
point and, for an f that evaluates batches, the exact values of a site from one
batch call (finding 39 of future_development/bug_audit_9.md). Here it is
compared with the plain scan, written again below: one f call and one full chain
of matrix products of the train per (site, value). The scan starts from random
points and from the pivots of the train.
"""
import random

import numpy as np

from pyqula.qutecipytk import crossinterpolate2
from pyqula.qutecipytk.globalpivot import DefaultGlobalPivotFinder, GlobalPivotSearchInput
from pyqula.qutecipytk.tensortrain.batcheval import make_batch_evaluatable
from pyqula.qutecipytk.tensortrain.core import TensorTrain


def _reference_scan(finder, input, f, abstol, rng):
    """one f call and one chain of products per (site, value)"""
    L = len(input.localdims)
    points = [[rng.randrange(input.localdims[p]) for p in range(L)]
              for _ in range(finder.nsearch)] + finder._pivot_seeds(input)
    points = [list(p) for p in dict.fromkeys(tuple(p) for p in points)]
    pivots = []
    for point in points:
        current = list(point)
        best_error = 0.0
        best_point = list(point)
        for p in range(L):
            for v in range(input.localdims[p]):
                current[p] = v
                error = abs(f(current) - input.current_tt(current))
                if error > best_error:
                    best_error = error
                    best_point = list(current)
            current[p] = point[p]
        if best_error > abstol*finder.tolmarginglobalsearch:
            pivots.append(tuple(best_point))
    return pivots[:finder.maxnglobalpivot]


def _case(dtype, localdims, seed):
    """a function with structure on many scales, and a train of it cut at a
    small bond dimension, so that its errors are large and spread"""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(3, len(localdims)))
    c = rng.normal(size=3) + (1j*rng.normal(size=3) if dtype == np.complex128 else 0)
    def f(x):
        x = np.asarray(x, dtype=float)
        return dtype(np.sum(c*np.cos(w @ x + 0.3*np.sin(x).sum())))
    tci, _, _ = crossinterpolate2(dtype, f, localdims, maxbonddim=4, maxiter=3,
                                  nsearchglobalpivot=0, maxnglobalpivot=0)
    return f, tci


def test_batched_global_pivot_finder_matches_the_plain_scan():
    for dtype in (np.float64, np.complex128):
        for localdims in ([2]*10, [4, 3, 2, 5, 2, 3]):
            f, tci = _case(dtype, localdims, seed=len(localdims))
            input = GlobalPivotSearchInput(localdims, TensorTrain.from_tt_like(tci), 1.0,
                                           tci.Iset, tci.Jset)
            finder = DefaultGlobalPivotFinder(nsearch=20, maxnglobalpivot=30,
                                              tolmarginglobalsearch=1.0)
            for seed in range(5):
                ref = _reference_scan(finder, input, f, 1e-3, random.Random(seed))
                assert len(ref) > 0 # the case does find pivots
                # a plain function, and one that evaluates a batch
                for g in (f, make_batch_evaluatable(dtype, f, localdims)):
                    new = finder(input, g, 1e-3, rng=random.Random(seed))
                    assert new == ref
