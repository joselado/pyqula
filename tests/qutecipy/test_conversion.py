import itertools

import numpy as np

from pyqula.qutecipytk.conversion import tci1_from_tci2, tci2_from_tci1, tci2_from_tensortrain
from pyqula.qutecipytk.indexset import isnested
from pyqula.qutecipytk.tci2 import crossinterpolate2, optimize
from pyqula.qutecipytk.tensortrain.core import TensorTrain


def test_tci1_tci2_roundtrip():
    def f(v):
        return 1.0 / (1.0 + sum(x ** 2 for x in v))

    localdims = [6] * 5
    tci2, ranks, errors = crossinterpolate2(np.float64, f, localdims, tolerance=1e-10)

    tci1 = tci1_from_tci2(tci2, f)
    assert tci1.rank() == tci2.rank()

    for idx in itertools.product(*[range(d) for d in localdims]):
        v = list(idx)
        assert np.isclose(tci1.evaluate(v), tci2.evaluate(v), atol=1e-8)

    tci2b = tci2_from_tci1(tci1)
    for idx in itertools.product(*[range(d) for d in localdims]):
        v = list(idx)
        assert np.isclose(tci2b.evaluate(v), f(v), atol=1e-8)


def test_tt_tci2_roundtrip():
    def f(v):
        return (1.0 + 2.0j) / (sum(x ** 2 for x in v) + 1)

    tci, ranks, errors = crossinterpolate2(np.complex128, f, [4] * 4, tolerance=1e-14, maxbonddim=5)
    tt = TensorTrain.from_tt_like(tci)
    tcib = tci2_from_tensortrain(tt, tolerance=1e-14)

    assert tt.rank() == 5
    assert tt.linkdims() == tci.linkdims()
    assert tt.sitedims() == [[4]] * 4

    assert tcib.rank() == 5
    assert tcib.linkdims() == tt.linkdims()
    assert tcib.sitedims() == [[4]] * 4

    for v in itertools.product(range(4), repeat=4):
        v = list(v)
        assert abs(tt.evaluate(v) - tci.evaluate(v)) < 1e-13
        assert abs(tcib.evaluate(v) - tci.evaluate(v)) < 1e-13

    optimize(tcib, f, tolerance=1e-14)
    for v in itertools.product(range(4), repeat=4):
        v = list(v)
        assert abs(tcib.evaluate(v) - f(v)) < 1e-13


def test_tci2_from_tensortrain_index_sets_match_the_site_tensors():
    # Graded bonds, so that the later sweeps truncate after Iset was already chosen.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        bonds = [1, 3, 5, 4, 1]
        tt = TensorTrain([
            rng.normal(size=(a, 3, b)) * 10.0 ** (-3 * np.arange(b)) for a, b in zip(bonds, bonds[1:])
        ])
        full = tt.fulltensor()
        for maxiter in (2, 3, 4):
            tci = tci2_from_tensortrain(TensorTrain(tt.sitetensors()), tolerance=1e-6, maxiter=maxiter)
            assert tci.sanity_check()
            assert tci.linkdims() == [T.shape[0] for T in tci.sitetensors()[1:]]
            tci.fill_sitetensors(lambda x: full[tuple(x)])
            assert np.max(np.abs(TensorTrain(tci.sitetensors()).fulltensor() - full)) < 1e-4 * np.max(np.abs(full))


def test_tci1_from_tci2_with_non_nested_pivots():
    def f(x):
        return float(full[tuple(x)])

    full = np.random.default_rng(0).normal(size=(3, 3, 3, 3))
    tci2, _, _ = crossinterpolate2(np.float64, f, [3] * 4, tolerance=1e-10)
    # Any set of the right size is a valid pivot set for TensorCI2, nested or not.
    tci2.Jset[1] = [(i, j) for i in range(3) for j in range(3)]
    tci2.Jset[2] = [(0,), (1,)]
    tci2.Iset[3] = tci2.Iset[3][:2]
    before = [list(s) for s in tci2.Jset]
    tci1 = tci1_from_tci2(tci2, f)
    assert tci2.Jset == before
    assert all(isnested(tci1.Jset[b + 1].fromint, tci1.Jset[b].fromint, "col") for b in range(3))
