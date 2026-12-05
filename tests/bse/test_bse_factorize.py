"""The low-rank factorization of the BSE kernel is EXACT.

bsetk/factorize.py rewrites every block of the BSE matrix as a diagonal
plus a sum of rank-one terms, one per non-zero entry of the real-space
interaction. Everything downstream of it -- the matrix-free iterative
solver and the quantics tensor-train solver -- is only as correct as that
rewrite, and it is exact rather than approximate, so it is tested against
the dense blocks kernel.build_blocks itself produces, to machine
precision.

The finite-Q cases are the ones that matter: the antiresonant block takes
W(-Q) and the coupling block's second pair index enters unconjugated, and
both are invisible at Q=0 (see kernel.build_blocks' comments). A
factorization that mixed them up would still pass every Q=0 check.
"""
import numpy as np
import pytest

from testutils import gapped_honeycomb
from pyqula.bsetk.pairbasis import PairBasis
from pyqula.bsetk.interaction import bare_interaction, density_interaction
from pyqula.bsetk.kernel import build_blocks
from pyqula.bsetk.factorize import KernelFactorization

NK = 6


def _model(name):
    h = gapped_honeycomb(spinful=False)
    return h, dict(V1=0.6, V2=0.2)


@pytest.mark.parametrize("name", ["honeycomb"])
@pytest.mark.parametrize("Q", [[0.17, 0., 0.]])
@pytest.mark.parametrize("kernel", ["full"])
def test_factorization_reproduces_dense_blocks(name, Q, kernel):
    h, kw = _model(name)
    W = bare_interaction(h, V=density_interaction(h, **kw))
    pb = PairBasis(h, Q=Q, nk=NK)
    A, Abar, B = build_blocks(pb, W, Wx=W, kernel=kernel)
    for block, ref in (("A", A), ("Abar", Abar), ("B", B)):
        f = KernelFactorization(pb, W, Wx=W, kernel=kernel, block=block)
        err = np.max(np.abs(f.to_dense() - ref))
        scale = max(1., np.max(np.abs(ref)))
        assert err / scale < 1e-13, (name, Q, kernel, block, err)
