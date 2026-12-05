"""integration="qtci" of the mean-field density matrix
(qtcitk/densitymatrix_qtci.py): the triangle weights of dmtk/simplexdm.py on
a 2^R x 2^R mesh whose band energies and band projectors come from quantics
cross interpolations. On the same mesh it must agree with
integration="triangle" to the interpolation tolerance, in a metal as in an
insulator."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.dmtk import simplexdm
from pyqula.qtcitk import densitymatrix_qtci
from pyqula.qtcitk.densitymatrix_qtci import get_dm_qtci
from pyqula.scftk.densitydensity import get_mf, Vinteraction


def test_get_dm_qtci_rejects_1d():
    """get_dm_qtci interpolates on a 2D or 3D mesh; a chain must fail
    loudly rather than silently integrating over the wrong domain."""
    h = geometry.chain().get_hamiltonian()
    v = {(0, 0, 0): np.zeros((1, 1), dtype=np.complex128)}
    with pytest.raises(NotImplementedError):
        get_dm_qtci(h, v, nk=4)


def _low_symmetry_metal():
    """Square-lattice metal with Rashba coupling and a tilted exchange
    field: complex projectors that vary along every band, and no spin
    symmetry left"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.5)
    h.add_exchange([0.4, 0., 0.1])
    return h


@pytest.mark.parametrize("nk", [8])
def test_qtci_matches_the_triangle_on_the_same_mesh_in_a_metal(nk):
    """The qtci density matrix is the triangle one on the 2^R mesh with
    interpolated fields, so every entry, with a Bloch phase and complex
    values, must agree with integration="triangle" at the same nk to the
    interpolation tolerance. The Fermi level comes from the qtci search,
    so the density matrix of the shifted Hamiltonian reuses its
    eigenpairs."""
    from pyqula.qtcitk.densitymatrix_qtci import (get_fermi4filling_qtci,
            dm_entries_qtci)
    h = _low_symmetry_metal().get_multicell()
    h.shift_fermi(-get_fermi4filling_qtci(h, 0.3, nk=nk, T=1e-3))
    ds = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    needed = {(d, i, j) for d in ds for i in range(2) for j in range(2)}
    dq = dm_entries_qtci(h, needed, nk=nk, T=1e-3)
    ref = simplexdm.get_dm(h, ds, nk=nk, T=1e-3)
    err = max(abs(dq[d][i, j]-ref[d][i, j]) for (d, i, j) in needed)
    assert err < 1e-6
    assert abs(ref[(1, 0, 0)][0, 1]) > 1e-2 # a nontrivial bond entry


@pytest.mark.parametrize("nk", [8])
def test_qtci_density_matrix_holds_requested_filling_in_a_metal(nk):
    """In a metal the charge of the triangle weights is continuous in the
    Fermi level, so the Fermi level found on the reconstructed mesh holds
    the filling to the interpolation tolerance, while the one of the
    uniform-mesh eigenvalue count does not."""
    from pyqula.qtcitk.densitymatrix_qtci import get_fermi4filling_qtci
    from pyqula.scftk.densitydensity import get_dm
    filling, T = 0.3, 1e-7
    v = {(0, 0, 0): np.array([[0, .5], [.5, 0]], dtype=np.complex128)}
    h0 = _low_symmetry_metal()
    target = filling*h0.intra.shape[0]
    h = h0.copy()
    h.shift_fermi(-get_fermi4filling_qtci(h, filling, nk=nk, T=T))
    n_new = np.trace(get_dm(h, v, nk=nk, integration="qtci", T=T)[(0, 0, 0)]).real
    assert abs(n_new-target) < 1e-6
    hold = h0.copy()
    hold.shift_fermi(-hold.get_fermi4filling(filling, nk=nk, T=T))
    n_old = np.trace(get_dm(hold, v, nk=nk, integration="qtci", T=T)[(0, 0, 0)]).real
    assert abs(n_new-target) < abs(n_old-target)


def test_get_dm_qtci_nambu_matches_dense_mesh():
    """The BdG path (required_elements_eh): a frozen spinful s-wave
    Hamiltonian's qtci density matrix agrees with a dense mesh on every
    entry the anomalous mean field reads, and so does that mean field."""
    from pyqula.kpmtk.densitymatrix_kpm import required_elements_eh
    h = geometry.square_lattice().get_hamiltonian()
    h.shift_fermi(-1.0)
    h.setup_nambu_spinor()
    h.add_swave(0.4)
    v = {(0, 0, 0): np.zeros((2, 2), dtype=np.complex128)}
    v[(0, 0, 0)][0, 1] = v[(0, 0, 0)][1, 0] = -1.5
    need = required_elements_eh(v)
    ds = sorted({d for (d, i, j) in need})
    ref = h.get_density_matrix(ds=ds, nk=80)
    dq = get_dm_qtci(h, v, nk=16)
    assert max(abs(dq[d][i, j]-ref[d][i, j]) for (d, i, j) in need) < 1e-2
    mq = get_mf(v, dq, has_eh=True)
    mr = get_mf(v, ref, has_eh=True)
    assert max(np.max(np.abs(mq[d]-mr[d])) for d in mr) < 3e-2
    assert max(np.max(np.abs(mr[d])) for d in mr) > 0.1 # nontrivial pairing


def test_qtci_total_energy_of_a_metal_is_the_triangle_one():
    """Under integration="qtci" the total energy of a nearly bare metal is
    the band energy of the triangle weights with the Bloechl term on the
    reconstructed mesh: it equals integration="triangle" at the same nk to
    the interpolation tolerance, and a dense exact sum to 1e-3 at nk=8,
    where the Gauss-Kronrod rule of the earlier qtci missed it by 4.8e-3."""
    from pyqula.klist import kmesh
    h0 = geometry.square_lattice().get_hamiltonian(has_spin=True)
    nk = 8
    kw = dict(U=1e-6, filling=0.3, nk=nk, mf="ferro", T=1e-7,
            return_total_energy=True, tol=1e-9, verbose=0)
    h, e = h0.copy().get_mean_field_hamiltonian(integration="qtci", **kw)
    ht, et = h0.copy().get_mean_field_hamiltonian(integration="triangle", **kw)
    assert abs(e-et) < 1e-6
    nkd = 400 # dense reference: sum the 0.6*nkd^2 lowest eigenvalues
    hk = h0.get_hk_gen()
    es = np.sort(np.array([np.linalg.eigvalsh(hk(k))
        for k in kmesh(2, nk=nkd)]).ravel())
    eref = es[:int(round(0.6*nkd**2))].sum()/nkd**2
    assert abs(e-eref) < 1e-3


def _scf_pair(model, nk, other="triangle"):
    """the qtci mean field of one model and the one of another integration
    on the same mesh, from the same guess"""
    if model == "square": # the partly polarized Hubbard ferromagnet
        h = geometry.square_lattice().get_hamiltonian(has_spin=True)
        kw = dict(U=6.0, filling=0.4, mf="ferro", T=1e-3)
    else: # a sublattice-imbalance insulator at half filling
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
        h.add_sublattice_imbalance(0.5)
        kw = dict(U=1.0, filling=0.5, mf="ferro", T=1e-7)
    out = []
    for integration in ("qtci", other):
        np.random.seed(1)
        out.append(Vinteraction(h.copy(), nk=nk, integration=integration,
            solver="broyden_mixing", tol=1e-8, load_mf=False,
            write=False, verbose=0, **kw))
    return out


def _magnetization(dm):
    n = dm.shape[0]
    return sum((dm[2*i, 2*i]-dm[2*i+1, 2*i+1]).real for i in range(n//2))


def test_qtci_scf_reaches_the_triangle_state_on_the_square_ferromagnet():
    """The square-lattice Hubbard ferromagnet (U=6, filling 0.4, T=1e-3) is
    a metal with both spin Fermi surfaces. The Gauss-Kronrod rule of the
    earlier qtci did not resolve them and converged to m=0.005 instead of
    m=0.474. The qtci mean field must now reach the triangle state of the
    same mesh: the same magnetization, Fermi level and total energy, with
    the filling exact."""
    sq, st = _scf_pair("square", 8)
    assert sq.converged and st.converged
    mq, mt = _magnetization(sq.dm[(0, 0, 0)]), _magnetization(st.dm[(0, 0, 0)])
    assert abs(mt) > 0.4 # the ferromagnet, not the paramagnet
    assert abs(mq-mt) < 1e-6
    assert abs(sq.hamiltonian.fermi-st.hamiltonian.fermi) < 1e-6
    assert abs(sq.total_energy-st.total_energy) < 1e-6
    assert abs(np.trace(sq.dm[(0, 0, 0)]).real-0.8) < 1e-6
