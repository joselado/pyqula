"""With the kernel switched off the BSE must reduce to the
independent-particle problem: every eigenvalue is a transition energy
e_c(k+Q) - e_v(k) of the underlying mean-field band structure."""
import numpy as np
import pytest

from testutils import gapped_ionic_chain


@pytest.mark.parametrize("Q", [[0.25, 0., 0.]])
def test_zero_kernel_gives_the_bare_transitions(Q):
    h = gapped_ionic_chain()
    W = {(0, 0, 0): np.zeros(h.intra.shape, dtype=np.complex128)}
    b = h.get_bse(V=W, Q=Q, nk=8, kernel="none")
    assert np.max(np.abs(np.sort(b.get_energies().real)
                         - np.sort(b.pairs.dE))) < 1e-10
