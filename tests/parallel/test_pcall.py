from pyqula import parallel


class _Multiplier:
    """Toy stand-in for a Hamiltonian-like object whose bound methods get
    parallelized over inputs, mirroring the real call-site shape used
    throughout the library (e.g. `lambda x: self.dos(energy=x, **kwargs)`)."""
    def __init__(self, factor):
        self.factor = factor

    def scale(self, x, offset=0):
        return x * self.factor + offset


def test_pcall_matches_serial_for_a_bound_method_closure():
    """pcall's results must not depend on how many processes were used."""
    obj = _Multiplier(3)
    kwargs = {"offset": 1}
    xs = list(range(12))
    fun = lambda x: obj.scale(x, **kwargs)
    serial = [fun(x) for x in xs]
    try:
        for n in (1, 2, 4):
            parallel.set_cores(n)
            assert parallel.pcall(fun, xs) == serial
    finally:
        parallel.set_cores(1)
