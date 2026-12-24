import itertools

import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("name", ["sy", "random"])
def test_kpm_dos_weighted_with_an_operator(name):
    """Tr[A delta(E-H)] from the Chebyshev expansion, for a matrix A that is
    not a projector, on an open chain with Rashba spin-orbit coupling and a
    tilted exchange field, against sum_n <n|A|n> times a Gaussian of the half
    width that the Jackson kernel gives. The vectors of the trace are here
    the basis ones, all of them once, so the trace has no noise"""
    g = geometry.chain().get_supercell(8)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_rashba(0.4)
    h.add_exchange([0.1, 0.4, 0.2])
    n = h.intra.shape[0]
    if name == "sy":
        A = h.get_operator("sy").get_matrix()
    else:  # a matrix with every entry complex, and no symmetry
        rng = np.random.default_rng(3)
        A = rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
        A = A+np.conjugate(A.T)
    (delta, es) = (0.2, np.linspace(-2., 2., 21))
    sig = delta/np.sqrt(2.*np.log(2.))
    (e, w) = np.linalg.eigh(np.array(h.intra))
    weights = np.sum(np.conjugate(w)*(A@w), axis=0).real
    gauss = np.exp(-(es[:, None]-e[None, :])**2/(2.*sig**2))
    ref = gauss@weights/(np.sqrt(2.*np.pi)*sig)
    basis = itertools.cycle(np.identity(n, dtype=complex))
    y = h.get_dos(energies=es, delta=delta, mode="KPM", operator=A,
                  ntries=n, frand=lambda: next(basis), write=False)[1]
    assert np.max(np.abs(y-ref)) < 0.05*np.max(np.abs(ref))
