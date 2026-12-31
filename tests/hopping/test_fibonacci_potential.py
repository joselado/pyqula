import numpy as np

from pyqula import potentials


def test_fibonacci_sequence_is_its_own_inflation():
    """The Fibonacci sequence does not change when every 0 becomes 0,1 and
    every 1 becomes 0. So the number of a site is the same in a chain of any
    length, and the pieces of the sequence fit together"""
    s = potentials.fibonacci(60)
    inflated = [y for x in s for y in ([0, 1] if x == 0 else [0])]
    assert np.array_equal(inflated[:60], s)
    for n in range(1, 30):
        assert np.array_equal(potentials.fibonacci(n), s[:n])
        assert np.array_equal(potentials.fibonacci(n, n0=20), s[20:20+n])
