"""algebra.get_representation and algebra.disentangle_manifold, the matrix
of an operator in a set of states and its eigenstates there, are the core
of the occupied-state filters of topologytk/occstates.py. They are matrix
products now; here they are compared with the double loops over pairs of
states they replace, written out below. The eigenvectors inside a
degenerate eigenvalue are not unique, so the comparison is on what does
not depend on that choice: the eigenvalues and the projector on the states
of each eigenvalue."""
import numpy as np
import scipy.linalg as dlg

from pyqula import algebra


def _loop_representation(wfs, A):
    n = len(wfs)
    ma = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            ma[i, j] = wfs[i]@A@np.conjugate(wfs[j])
    return ma


def _loop_disentangle(wfs, A):
    evals, evecs = dlg.eigh(_loop_representation(wfs, A))
    out = []
    for v in np.conjugate(evecs.T):
        wf = wfs[0]*0.0j
        for (i, iv) in enumerate(v): wf = wf + iv*wfs[i]
        out.append(wf)
    return evals, out


def _states_and_operator(seed=0, dim=12, n=6):
    """n orthonormal states, stored as rows, and a Hermitian operator with
    a degenerate spectrum, +1 and -1 as s_z has, that maps the span of the
    states into itself, as s_z does with the occupied states of a spin
    conserving Hamiltonian: A is n/2 times +1 and n/2 times -1 on them"""
    rng = np.random.default_rng(seed)
    def unitary(m):
        return np.linalg.qr(rng.normal(size=(m, m))
                            + 1j*rng.normal(size=(m, m)))[0]
    q = unitary(dim)
    A = q@np.diag([1.]*(dim//2) + [-1.]*(dim - dim//2))@np.conjugate(q.T)
    cols = list(range(n//2)) + list(range(dim//2, dim//2 + n - n//2))
    w = q[:, cols]@unitary(n) # mixed inside the span, in no sector
    return list(np.conjugate(w.T)), A


def _projector(states):
    v = np.array(states)
    return np.conjugate(v.T)@v


def test_representation_is_the_loop_one():
    wfs, A = _states_and_operator()
    assert np.max(np.abs(algebra.get_representation(wfs, A)
                         - _loop_representation(wfs, A))) < 1e-12
    # a 2d array of states, one per row, works as the list does
    assert np.max(np.abs(algebra.get_representation(np.array(wfs), A)
                         - _loop_representation(wfs, A))) < 1e-12


def test_disentangle_gives_the_loop_eigenvalues_and_sectors():
    wfs, A = _states_and_operator(seed=1)
    evals, out = algebra.disentangle_manifold(wfs, A)
    evals0, out0 = _loop_disentangle(wfs, A)
    assert np.max(np.abs(evals - evals0)) < 1e-12
    assert len(out) == len(wfs) and all(np.ndim(w) == 1 for w in out)
    # the new states diagonalize A, with the eigenvalues returned
    ma = algebra.get_representation(out, A)
    assert np.max(np.abs(ma - np.diag(evals))) < 1e-12
    # and the states of each group of eigenvalues span the loop's ones
    for sign in (1, -1):
        p = _projector([w for (e, w) in zip(evals, out) if sign*e > 0.])
        p0 = _projector([w for (e, w) in zip(evals0, out0) if sign*e > 0.])
        assert np.max(np.abs(p - p0)) < 1e-10
