"""The iterative solver converges above a dense cluster of excitons.

On the spinful ionic chain at nk=1024 the lowest exciton is a bound 4-fold
level, and above it sits a quasi-continuum of 4-fold levels spaced by
about 3e-5. With neig=5 or 8 the LOBPCG block ends inside that continuum.
Restarted every 20 iterations, the solver stalled there at a residual of
4e-6 whatever maxiter was, and the energies came out 8e-9 to 2e-8 off the
dense ones, the 4-fold level split. The dense solver is the oracle."""
import warnings

import numpy as np
import pytest

from testutils import gapped_ionic_chain
from pyqula.bsetk.interaction import density_interaction

NK = 1024


@pytest.fixture(scope="module")
def chain():
    h = gapped_ionic_chain()
    V = density_interaction(h, U=1.0, V1=0.5)
    ed = np.sort(np.real(h.get_bse(V=V, nk=NK, tda=True,
                                   vectors=False).energies))
    return h, V, ed


@pytest.mark.parametrize("neig", [5, 8])
def test_iterative_solver_converges_above_a_dense_cluster(chain, neig):
    h, V, ed = chain
    with warnings.catch_warnings():
        warnings.simplefilter("error") # a stalled solve warns
        ei = np.sort(np.real(h.get_bse(V=V, nk=NK, tda=True,
                     solver="iterative", neig=neig).energies))
    assert len(ei) == neig
    assert np.max(np.abs(ei - ed[:neig])) < 1e-12
