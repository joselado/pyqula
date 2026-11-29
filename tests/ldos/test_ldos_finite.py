"""ldos.ldos_finite, the local DOS of an open chain of n cells built from
the eigenstates near the Fermi energy, against a direct diagonalization of
the same finite chain. It used to raise a size mismatch for every n>1, and
it weighted each state with |psi| instead of |psi|^2."""
import numpy as np
import pytest

from pyqula import geometry, algebra
from pyqula import ldos


def _direct(h, n, nwf, e, delta):
    """The same Lorentzian sum, from all the eigenstates of the open chain"""
    g = h.geometry.supercell(n)
    g.set_finite()
    hf = g.get_hamiltonian(has_spin=h.has_spin)
    (es, ws) = np.linalg.eigh(algebra.todense(hf.intra))
    ind = np.argsort(np.abs(es))[0:nwf] # the states closest to zero
    d = np.zeros(len(es))
    for j in ind:
        d += np.abs(ws[:, j])**2/(1. + ((es[j] - e)/delta)**2)
    if h.has_spin: d = d[0::2] + d[1::2] # sum the two spin channels
    return d


@pytest.mark.parametrize("has_spin", [False, True])
def test_agrees_with_direct_diagonalization(has_spin):
    h = geometry.chain().get_hamiltonian(has_spin=has_spin)
    n, e, delta = 10, 0.1, 0.3
    nwf = 4 if not has_spin else 8 # spin doubles every level
    d0 = ldos.ldos_finite(h, e=e, n=n, nwf=nwf, delta=delta, write=False)
    d1 = _direct(h, n, nwf, e, delta)
    assert len(d0) == n # one entry per site
    assert np.allclose(d0, d1, atol=1e-8)
