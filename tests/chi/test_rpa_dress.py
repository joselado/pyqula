"""The RPA dressing chi0 (1 - V chi0)^-1 is one batched solve of
(1 - chi0 V) X = chi0, the push-through identity, on the CPU and under the
package-wide switch on the device (chitk/rpadress.py).

The stack holds a frame whose kernel 1 - V chi0 has a singular value of
1e-9, next to an instability. There the solve and the explicit inverse
differ by about the condition number times the machine precision, so the
comparison is scaled by it, and the residual of the linear system is the
check that does not depend on it. An exactly singular kernel is refused on
both routes, as the inverse was, rather than returning inf or nan."""
import numpy as np
import pytest

from pyqula.chitk import rpadress
from testutils import gpu_backend

N, NW = 8, 6
SMALL = 1e-9 # the smallest singular value of the nearly singular frame


def _stack():
    rng = np.random.default_rng(3)
    c = rng.normal(size=(NW, N, N)) + 1j*rng.normal(size=(NW, N, N))
    V = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N))
    V = (V + V.conj().T)/2.
    # frame 2: 1 - V c = U diag(s) W with s_min = SMALL, so V = (1 - M) c^-1
    U, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)))
    W, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)))
    s = np.linspace(1., 2., N)
    s[0] = SMALL
    M = U@np.diag(s)@W
    Vs = np.array([V for i in range(NW)])
    Vs[2] = (np.identity(N) - M)@np.linalg.inv(c[2])
    return c, Vs


def _check(x, c, Vs):
    iden = np.identity(N)
    for w in range(NW):
        k = iden - Vs[w]@c[w]
        ref = c[w]@np.linalg.inv(k)
        cond = np.linalg.cond(k)
        assert np.linalg.norm(x[w] - ref) < 1e-13*cond*np.linalg.norm(ref)
        res = (iden - c[w]@Vs[w])@x[w] - c[w] # the system that is solved
        assert np.linalg.norm(res) < 1e-13*np.linalg.norm(c[w])*(
                1. + np.linalg.norm(Vs[w])*np.linalg.norm(x[w]))


def test_batched_dressing_against_the_inverse_on_cpu_and_device(monkeypatch):
    c, Vs = _stack()
    x = rpadress.dress(c, Vs)
    _check(x, c, Vs)
    # one interaction for every frequency, the shape of the callers
    x1 = rpadress.dress(c, Vs[0])
    assert np.allclose(x1, [ci@np.linalg.inv(np.identity(N) - Vs[0]@ci)
                            for ci in c], rtol=0., atol=1e-10)
    # the device route, reached through the switch (the spy) and in a
    # chunk smaller than the stack, so the padded last chunk is used too
    from pyqula.chitk import rpadressjax
    calls = []
    def spy(*a):
        calls.append(1)
        return solve(*a)
    solve = rpadressjax.solve_chunk
    monkeypatch.setattr(rpadressjax, "solve_chunk", spy)
    monkeypatch.setattr(rpadress, "CHUNK_ENTRIES", 4*N*N)
    with gpu_backend():
        xd = rpadress.dress(c, Vs)
        xd1 = rpadress.dress(c, Vs[0])
    assert len(calls) == 4, "the dressing ignored the switch"
    _check(xd, c, Vs)
    assert np.allclose(xd1, x1, rtol=0., atol=1e-10)
    # an exactly singular kernel, 1 - V c = diag(0, 1, ...), is refused
    one = np.array([np.identity(N)])
    Vsing = np.diag([1.] + [0.]*(N - 1))
    with pytest.raises(np.linalg.LinAlgError):
        rpadress.dress(one, Vsing)
    with gpu_backend():
        with pytest.raises(np.linalg.LinAlgError):
            rpadress.dress(one, Vsing)
