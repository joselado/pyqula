"""The unitarization of the S-matrix (algebratk/unitary.make_unitary) is
the polar factor of the matrix, S (S^dag S)^(-1/2). The divide and conquer
SVD of some LAPACK builds refuses benign matrices with "SVD did not
converge", so the routine falls back to the QR-iteration driver."""
import numpy as np
import scipy.linalg

from pyqula.algebratk import unitary


def _near_unitary(n=12, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    q, _ = np.linalg.qr(a)
    return q + 1e-3*(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))


def _polar(m):
    w, v = np.linalg.eigh(np.conjugate(m).T@m)
    return m@v@np.diag(w**-0.5)@np.conjugate(v).T


def test_make_unitary_is_the_polar_factor():
    m = _near_unitary()
    u = unitary.make_unitary(m)
    assert np.allclose(u@np.conjugate(u).T, np.identity(len(m)), atol=1e-12)
    assert np.allclose(u, _polar(m), atol=1e-12)


def test_a_refused_divide_and_conquer_svd_falls_back(monkeypatch):
    svd = scipy.linalg.svd
    drivers = []

    def picky_svd(a, *args, lapack_driver="gesdd", **kwargs):
        drivers.append(lapack_driver)
        if lapack_driver == "gesdd":
            raise np.linalg.LinAlgError("SVD did not converge")
        return svd(a, *args, lapack_driver=lapack_driver, **kwargs)

    monkeypatch.setattr(unitary.lg, "svd", picky_svd)
    m = _near_unitary()
    u = unitary.make_unitary(m)
    assert drivers == ["gesdd", "gesvd"]
    assert np.allclose(u, _polar(m), atol=1e-12)
