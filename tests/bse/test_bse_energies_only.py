"""The dense BSE gives the same energies with and without eigenvectors.

vectors=False skips the eigenvectors of eigh and, in the full problem, the
triangular back-solve; exciton_bands, exciton_energies and
exciton_binding_energies use it, since they read only the energies. The
eigenvalues must not move beyond roundoff, at finite Q, under the
Tamm-Dancoff approximation and without it, and also on the general solver
that the Cholesky failure of an unstable reference falls back to."""
import numpy as np
import pytest

from pyqula.bsetk.interaction import density_interaction
from pyqula.bsetk.solve import BSE, solve_pseudo_hermitian
from testutils import gapped_honeycomb


def _system():
    h = gapped_honeycomb(spinful=True)
    return h, density_interaction(h, U=1.0, V1=0.5)


@pytest.mark.parametrize("tda", [True, False])
def test_energies_do_not_depend_on_vectors(tda):
    h, W = _system()
    Q = [0.1, 0.05, 0.]
    ref = BSE(h, V=W, nk=5, Q=Q, tda=tda)
    got = BSE(h, V=W, nk=5, Q=Q, tda=tda, vectors=False)
    assert got.amplitudes is None and got.amplitudesY is None
    e0, e1 = ref.get_energies(), got.get_energies()
    assert e0.shape == e1.shape
    assert np.max(np.abs(e0 - e1)) < 1e-11


def test_exciton_bands_and_binding_energies_unchanged():
    h, W = _system()
    qs, es = h.get_exciton_bands(V=W, nk=4, nq=3, n=6, write=False)
    qs0, es0 = h.get_exciton_bands(V=W, nk=4, nq=3, n=6, write=False,
                                   vectors=True)
    assert np.array_equal(qs, qs0)
    assert np.max(np.abs(es - es0)) < 1e-11
    b = h.get_exciton_binding_energies(V=W, nk=4)
    b0 = BSE(h, V=W, nk=4).get_binding_energies()
    assert np.max(np.abs(b - b0)) < 1e-11


def test_cholesky_fallback_gives_the_same_eigenvalues():
    """An S@H that is not positive definite (an unstable reference)
    goes through the general solver, with or without vectors"""
    rng = np.random.default_rng(1)
    n = 6
    A = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    A = (A + A.conj().T)/2. # indefinite, so the Cholesky fails
    B = 0.3*(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))
    H = np.block([[A, B], [-B.conj().T, -np.conj(A)]])
    e0, w0 = solve_pseudo_hermitian(H, positive=True)
    e1, w1 = solve_pseudo_hermitian(H, positive=True, vectors=False)
    assert w1 is None and w0 is not None
    assert len(e0) == len(e1) == 2*n # the fallback keeps every eigenvalue
    dist = np.abs(e0[:, None] - e1[None, :])
    assert np.max(np.min(dist, axis=0)) < 1e-8
    assert np.max(np.min(dist, axis=1)) < 1e-8


@pytest.mark.parametrize("screening", [None, "rpa"])
def test_tda_builds_the_same_resonant_block(screening):
    """Under the Tamm-Dancoff approximation only A is built, through the
    factorized route of a real-space interaction and through the loop of
    a tabulated screened one; it is the A of the full build"""
    from pyqula.bsetk.kernel import build_blocks
    h, W = _system()
    Q = [0.1, 0.05, 0.]
    b = BSE(h, V=W, nk=4, Q=Q, tda=True, screening=screening)
    assert b.Abar is None and b.B is None
    A, Abar, B = build_blocks(b.pairs, b.W, Wx=b.Wx)
    assert Abar is not None and B is not None
    assert np.max(np.abs(b.A - A)) == 0.


def test_dense_window_of_the_qpath_maps_is_unchanged():
    """The energy window of exciton_structure_factor with energies=None
    comes from an energies-only BSE on the dense route, and is the one
    the solver with eigenvectors gives"""
    from pyqula.bsetk.spectral import _Dense
    h, W = _system()
    kw = dict(V=W)
    for q in ([0., 0., 0.], [0.2, 0.1, 0.]):
        b0 = _Dense(h, q, 4, None, kw).bounds()
        b1 = _Dense.window(h, q, 4, None, kw)
        assert np.max(np.abs(np.array(b0) - np.array(b1))) < 1e-11
