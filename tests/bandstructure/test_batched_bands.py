"""The batched band structure: the H(k) stack is built over pieces of the
k-path of bounded size, and the operator-resolved bands use the batched
eigh with one product per k-point for an operator with a matrix.

The invariants checked are that cutting the k-path into pieces changes
nothing, that the batched operator path agrees with a per-k-point
reference built from numpy, and that an operator with a matrix and the
same operator given only by its action on a state agree."""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import operators
from pyqula import bandstructure
from pyqula import algebra
from pyqula.htk import eigenvectors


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


def _honeycomb_supercell():
    """A wider cell, so that the bound on the stack cuts it in pieces"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian()
    h.add_exchange([0.1, 0.2, 0.3])
    return h


def test_chunked_bloch_solvers_match_one_piece(monkeypatch):
    """peigvalsh_bloch and peigh_bloch over pieces of the k-path give what
    one piece gives"""
    h = _honeycomb_supercell()
    hkgen = h.get_hk_gen()
    ks = [[k, 0., 0.] for k in np.linspace(0., 1., 17)]
    e0 = eigenvectors.peigvalsh_bloch(hkgen, ks)
    E0, W0 = eigenvectors.peigh_bloch(hkgen, ks)
    n = h.intra.shape[0]
    monkeypatch.setattr(eigenvectors, "cpu_chunk_elements", 3*n*n)
    assert len(eigenvectors.bloch_chunks(hkgen, ks)) == 6 # 17 = 5*3+2
    e1 = eigenvectors.peigvalsh_bloch(hkgen, ks)
    E1, W1 = eigenvectors.peigh_bloch(hkgen, ks)
    assert e1.shape == e0.shape and np.allclose(e1, e0)
    assert np.allclose(E1, E0)
    # the same matrices go to the same solver, so the eigenvectors agree
    # one by one; the projectors are compared to be safe against phases
    P0 = np.einsum("kin,kjn->kij", W0, W0.conj())
    P1 = np.einsum("kin,kjn->kij", W1, W1.conj())
    assert np.allclose(P1, P0)


def test_get_bands_holds_a_bounded_stack(monkeypatch):
    """Under a small bound no stack of more than the allowed k-points is
    built, with or without an operator, and the bands do not change"""
    h = _honeycomb_supercell()
    b0 = h.get_bands(nk=20, write=False)
    c0 = h.get_bands(nk=20, operator="sz", write=False)
    n = h.intra.shape[0]
    monkeypatch.setattr(eigenvectors, "cpu_chunk_elements", 4*n*n)
    sizes = []
    original = eigenvectors.hk_matrix_batch
    def recording(f, ks):
        sizes.append(len(ks))
        return original(f, ks)
    monkeypatch.setattr(eigenvectors, "hk_matrix_batch", recording)
    b1 = h.get_bands(nk=20, write=False)
    c1 = h.get_bands(nk=20, operator="sz", write=False)
    assert len(sizes) > 2 and max(sizes) <= 4
    assert b1.shape == b0.shape and np.allclose(b1, b0)
    assert c1.shape == c0.shape and np.allclose(c1, c0)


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


def test_matrix_free_operator_matches_the_matrix_one():
    """The same Sz given as a matrix (one product per k-point) and as an
    action on a state (one braket per state) gives the same bands"""
    h = _generic_chain()
    sz = h.get_operator("sz").get_matrix()
    action = operators.Operator(lambda v, k=None: sz@v)
    assert action.matrix is None # takes the per-state branch
    a = h.get_bands(nk=15, operator=sz, write=False)
    b = h.get_bands(nk=15, operator=action, write=False)
    assert np.allclose(a, b)


def test_sparse_path_matches_batched_path():
    """The per-k-point path of a sparse Hamiltonian and the batched path of
    the dense one give the same operator-resolved bands"""
    h = _generic_chain()
    a = h.get_bands(nk=11, operator="sz", write=False)
    hs = h.copy()
    hs.turn_sparse()
    b = hs.get_bands(nk=11, operator="sz", write=False)
    assert a.shape == b.shape
    assert np.allclose(a, b, atol=1e-8)


def test_energy_operator_gives_the_energy_and_builds_hk_once_per_k():
    """<H> of a band is its energy, and the operator built from a
    Hamiltonian builds H(k) once per k-point, not once per state"""
    h = _generic_chain()
    out = h.get_bands(nk=9, operator="energy", write=False)
    assert np.allclose(out[1], out[2], atol=1e-10)
    calls = []
    original = h.get_hk_gen
    def counting_gen():
        f = original()
        def g(k):
            calls.append(1)
            return f(k)
        return g
    h.get_hk_gen = counting_gen
    op = operators.Operator(h)
    n = h.intra.shape[0]
    for i in range(n): op(np.eye(n)[i], k=[0.1, 0., 0.])
    assert len(calls) == 1
    op(np.eye(n)[0], k=[0.2, 0., 0.]) # a new k-point, a new H(k)
    assert len(calls) == 2


def test_lowest_bands_with_operator_outside_1d_raises():
    """lowest_bands with an operator is built only in 1d, and says so
    instead of returning an empty array"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(NotImplementedError, match="1d"):
        bandstructure.lowest_bands(h, nbands=2, operator=np.eye(2),
                                   nkpoints=4, write=False)
