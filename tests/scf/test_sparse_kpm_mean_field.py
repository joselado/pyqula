
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

from pyqula import geometry, meanfield
from pyqula.kpmtk.densitymatrix_kpm import get_band_energy_kpm
from pyqula.scftk.densitydensity_kpm import Vinteraction_kpm


def _dense(m):
    return m.toarray() if issparse(m) else np.asarray(m)


def _model(case, sparse):
    """The same model built as a dense and as a sparse Hamiltonian"""
    if case == "honeycomb with V1":
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True,
                is_sparse=sparse)
        return h, dict(U=2.5, V1=0.5, filling=0.5, nk=4), "ferro"
    if case == "Nambu island": # pairing, Rashba and an in-plane field
        g = geometry.triangular_lattice().get_supercell(3)
        g.dimensionality = 0
        h = g.get_hamiltonian(has_spin=True, is_sparse=sparse)
        h.add_rashba(0.2)
        h.add_exchange([0.1, 0., 0.])
        h.setup_nambu_spinor()
        return h, dict(U=-2.0, filling=0.4, nk=1), "swave"


def _run(case, sparse, **kw):
    h, model, mode = _model(case, sparse)
    np.random.seed(7)
    mf = meanfield.guess(_model(case, False)[0], mode=mode) # the same guess
    if not isinstance(mf, dict): mf = {(0, 0, 0): mf}
    mf = {k: (csr_matrix(m) if sparse else _dense(m)) for (k, m) in mf.items()}
    return Vinteraction_kpm(h, mf=mf, npol=60, mix=0.5, T=1e-2, verbose=0,
            write=False, **{**model, **kw}) # kw overrides the model


@pytest.mark.parametrize("case", ["Nambu island"])
def test_sparse_engine_follows_the_dense_one(case):
    """A sparse Hamiltonian goes through the sparse KPM engine
    (scftk/sparsemeanfield.py), which holds the interaction, the density
    matrix and the mean field as sparse matrices; it computes the same
    density matrix from the same moments, so the mean field after several
    iterations is the dense engine's to roundoff, and the Hamiltonian stays
    sparse throughout"""
    dense = _run(case, False, maxiter=6)
    sparse = _run(case, True, maxiter=6)
    assert issparse(sparse.hamiltonian.intra)
    for key in dense.mf:
        err = np.max(np.abs(_dense(dense.mf[key]) - _dense(sparse.mf[key])))
        assert err < 1e-10, (case, key, err)


def test_sparse_interaction_is_the_dense_one():
    """The interaction built with a KD-tree (V1, V2, V3 on their shells, U
    onsite, Vr up to rcut) is the one the dense builder makes by evaluating
    every pair, on a lattice whose shells sit within the two cells the
    dense builder looks at"""
    kw = dict(U=1.0, V1=0.4, V2=0.2, V3=0.1, Vr=lambda r1, r2:
            0.3*np.exp(-np.linalg.norm(r1 - r2)), rcut=2.5, maxiter=0)
    v0 = _run("honeycomb with V1", False, **kw).v
    v1 = _run("honeycomb with V1", True, **kw).v
    assert sorted(v0) == sorted(v1)
    for key in v0:
        assert np.max(np.abs(_dense(v0[key]) - _dense(v1[key]))) < 1e-14


@pytest.mark.parametrize("nambu", [True])
def test_kpm_band_energy_converges_to_the_exact_one(nambu):
    """The total energy of the sparse engine takes the band energy from the
    KPM density matrix on the hoppings, Tr(H rho), and with Nambu adds the
    trace of the electron block and halves, as spectrum.total_energy does;
    it converges to the sum of the occupied eigenvalues as npol grows"""
    g = geometry.triangular_lattice().get_supercell(3)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True, is_sparse=True)
    h.add_rashba(0.2)
    h.add_exchange([0.3, 0., 0.2])
    h.add_onsite(0.4)
    if nambu: h.add_swave(0.3)
    ed = h.get_total_energy(nk=1)
    err = [abs(get_band_energy_kpm(h, nk=1, npol=npol, T=1e-7) - ed)/abs(ed)
            for npol in [100, 400]]
    assert err[1] < 1e-4 and err[1] < err[0]/10.


def _vj_model(sparse, nambu):
    g = geometry.honeycomb_lattice().get_supercell(2) if not nambu else \
            geometry.triangular_lattice().get_supercell(2)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True, is_sparse=sparse)
    h.add_rashba(0.2)
    if nambu:
        h.add_exchange([0.1, 0., 0.])
        h.setup_nambu_spinor()
    return h


def _same_guess(nambu, sparse):
    np.random.seed(3)
    mf = meanfield.guess(_vj_model(False, nambu), mode="swave" if nambu
            else "randomXY")
    if not isinstance(mf, dict): mf = {(0, 0, 0): mf}
    return {k: (csr_matrix(m) if sparse else _dense(m)) for (k, m) in mf.items()}


def test_sparse_exchange_mean_field_follows_the_dense_one():
    """h.get_mean_field_hamiltonian(integration="kpm"), VJinteraction, takes
    the sparse engine for a sparse Hamiltonian too: the exchange channels x
    and y are decoupled in a rotated spin frame, which needs the density
    matrix on whole 2x2 spin blocks, and the mean field is the dense KPM
    path's to roundoff"""
    from pyqula.scftk.spinspin import VJinteraction
    kw = dict(U=1.0, J1=0.6, J1z=0.2, filling=0.5, nk=1, integration="kpm",
            npol=60, maxiter=6, mix=0.5, T=1e-2)
    dense = VJinteraction(_vj_model(False, False), mf=_same_guess(False, False), **kw)
    sparse = VJinteraction(_vj_model(True, False), mf=_same_guess(False, True), **kw)
    assert issparse(sparse.hamiltonian.intra)
    for key in dense.mf:
        assert np.max(np.abs(_dense(dense.mf[key]) - _dense(sparse.mf[key]))) < 1e-10
