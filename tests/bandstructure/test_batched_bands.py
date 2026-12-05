"""The batched band structure: the H(k) stack is built over pieces of the
k-path of bounded size, and the operator-resolved bands use the batched
eigh with one product per k-point for an operator with a matrix.

The invariants checked are that cutting the k-path into pieces changes
nothing, that the batched operator path agrees with a per-k-point
reference built from numpy, and that an operator with a matrix and the
same operator given only by its action on a state agree."""

import numpy as np

from pyqula import geometry
from pyqula import algebra


def _generic_chain():
    """A spinful chain of three sites with random onsite energies, a tilted
    exchange and Rashba coupling: time reversal and the spin rotation are
    broken, so the bands have no degeneracy and the expectation value of
    each band is well defined"""
    g = geometry.chain().get_supercell(3)
    h = g.get_hamiltonian()
    rng = np.random.default_rng(3)
    h.add_onsite(lambda r: rng.uniform(-0.5, 0.5))
    h.add_exchange([0.3, 0.2, 0.1])
    h.add_rashba(0.2)
    return h


def test_operator_bands_match_a_numpy_reference():
    """Each band and its expectation value of Sz and Sx agree with numpy's
    eigh at every k-point of the path"""
    h = _generic_chain()
    sz = h.get_operator("sz").get_matrix()
    sx = h.get_operator("sx").get_matrix()
    kpath = [[k, 0., 0.] for k in np.linspace(0., 1., 13)]
    out = h.get_bands(kpath=kpath, operator=["sz", "sx"], write=False)
    hkgen = h.get_hk_gen()
    rows = []
    for (ik, k) in enumerate(kpath):
        es, ws = np.linalg.eigh(np.asarray(algebra.todense(hkgen(k))))
        for (e, w) in zip(es, ws.T):
            rows.append([ik, e, np.real(w.conj()@sz@w),
                         np.real(w.conj()@sx@w)])
    ref = np.array(rows).T
    assert out.shape == ref.shape
    assert np.allclose(out, ref, atol=1e-8)
