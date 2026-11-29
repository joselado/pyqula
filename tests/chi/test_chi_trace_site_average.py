"""The trace mode of chiAB_q gives the mean over the site projectors.

With the default site projectors, chiAB_q(mode="trace") (the mode of
h.get_chi) averages the products of the projected matrix elements over the
sites before the Lindhard sum, which is linear in them; passing the same
projectors as projs= runs the sum once per projector instead. The two must
agree to roundoff, for an operator that couples different sites as well,
where it matters that the projector stands on the left of A and of B."""
import numpy as np
import pytest

from pyqula import geometry, operators
from pyqula.chitk.chiAB import chiAB_q


def _spinful():
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
        has_spin=True)
    h.add_onsite(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_rashba(0.2)
    return h


def _spinless():
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
        has_spin=False)
    h.add_onsite(0.2)
    h.add_sublattice_imbalance(0.3)
    return h


def _nonlocal(h, seed):
    """A random Hermitian operator that couples every pair of orbitals"""
    n = h.intra.shape[0]
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    return m + m.conj().T


@pytest.mark.parametrize("case", ["density", "sz", "nonlocal", "spinless"])
def test_trace_is_the_mean_over_the_site_projectors(case):
    h = _spinless() if case == "spinless" else _spinful()
    kw = {}
    if case == "sz": kw = dict(A="sz", B="sz")
    if case == "nonlocal": kw = dict(A=_nonlocal(h, 1), B=_nonlocal(h, 2))
    projs = [operators.index(h, n=[i]) for i in range(len(h.geometry.r))]
    es = np.linspace(-2., 2., 13)
    q = [0.1, 0.03, 0.]
    _, fast = chiAB_q(h, energies=es, q=q, nk=3, mode="trace", **kw)
    _, ref = chiAB_q(h, energies=es, q=q, nk=3, mode="trace", projs=projs,
                     **kw)
    assert np.max(np.abs(ref)) > 1e-3 # a response that is not zero
    assert np.max(np.abs(fast - ref)) < 1e-12*max(1., np.max(np.abs(ref)))
