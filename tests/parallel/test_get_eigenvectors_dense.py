import numpy as np

from pyqula import geometry, algebra
from pyqula.htk.eigenvectors import get_eigenvectors, hk_matrix_batch


def _serial_reference(h, nk):
    from pyqula.klist import kmesh
    f = h.get_hk_gen()
    kp = kmesh(h.dimensionality, nk=nk)
    vvs = [algebra.eigh(f(k)) for k in kp]
    nume = sum(len(v[0]) for v in vvs)
    eigvecs = np.zeros((nume, h.intra.shape[0]), dtype=np.complex128)
    eigvals = np.zeros(nume)
    iv = 0
    for ik in range(len(kp)):
        vv = vvs[ik]
        for (e, v) in zip(vv[0], vv[1].transpose()):
            eigvecs[iv] = v.copy(); eigvals[iv] = e.copy(); iv += 1
    return eigvals, eigvecs


def max_eigenpair_residual(h, es, vs, ks):
    """Return max_i || H(k_i) v_i - e_i v_i ||.

    This is the oracle for eigenvector CONTENT. Unlike the
    conj(vs).T@vs contraction that used to be used here, it is not a
    completeness identity: it is zero only if every row of vs really is
    an eigenvector of this h at its own k-point, with the eigenvalue
    reported next to it. It is invariant under the phase of each
    eigenvector and under degeneracies, which is what makes it usable
    to compare two independent diagonalizations."""
    hks = hk_matrix_batch(h.get_hk_gen(), ks)  # H(k) for every state's k
    resid = np.einsum("iab,ib->ia", hks, vs) - es[:, None]*vs
    return np.max(np.abs(resid))


def test_get_eigenvectors_dense_matches_serial_reference():
    """get_eigenvectors' dense branch is now batched through numba prange
    (parallel_diagonalization); eigenvalues must match the per-k scipy
    reference exactly, and the eigenvectors must solve the eigenvalue
    problem of the very same h, checked through the residual rather than
    through a contraction that any complete orthonormal set satisfies."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    new_es, new_vs, new_ks = get_eigenvectors(h, nk=5, kpoints=True)
    old_es, old_vs = _serial_reference(h, nk=5)
    assert np.allclose(np.sort(new_es), np.sort(old_es))
    assert max_eigenpair_residual(h, new_es, new_vs, new_ks) < 1e-10
