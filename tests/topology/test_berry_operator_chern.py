import numpy as np

from pyqula import geometry
from pyqula import klist
from pyqula import topology


def _occupied_berry(h, k, delta):
    """delta*Re<occ|B(k,E_occ)|occ> of the lower band of a two-band model"""
    hk = h.get_hk_gen()(k)
    hk = np.array(hk.todense()) if hasattr(hk, "todense") else np.array(hk)
    w = np.linalg.eigh(hk)[1][:, 0]
    op = h.get_operator("berry", delta=delta)
    return np.real(op.braket(w, k=k))


def test_berry_operator_gives_the_chern_number_and_the_curvature():
    """The Berry operator B(k,E) on the occupied band of the Haldane model:
    its mean over the Brillouin zone is the Chern number of h.get_chern(),
    with the a1, a2 order of get_chern, and at a point of small curvature
    delta*<occ|B|occ> is the Wilson curvature over 2 pi, in the dense and in
    the sparse branch, up to the (delta/gap)^2 of the broadening"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    nk = 18
    c = h.get_chern(nk=nk, write=False)
    assert np.isclose(c, 1., atol=1e-3)
    ks = klist.kmesh(2, nk=nk)
    cb = np.mean([_occupied_berry(h, k, 0.02) for k in ks])
    assert np.isclose(cb, c, atol=1e-2)
    k = np.array([0.31, 0.17, 0.])
    omega = topology.berry_curvature(h, k, dk=1e-4)/(2.*np.pi)
    hs = h.copy()
    hs.turn_sparse()
    for hi in (h, hs):
        assert np.isclose(_occupied_berry(hi, k, 0.01), omega, rtol=1e-2)


def test_the_curvature_of_a_band_in_any_unit_of_energy():
    """The Berry operator with its own broadening gives the Kubo curvature of
    each band over 2 pi, which does not change when the energies are
    multiplied by a number, also with a gap much smaller than the hopping"""
    k = [1./3., 1./3., 0.] # where the gap is 9*t2
    for (t2, unit) in [(0.1, 1.), (0.1, 0.01), (0.01, 1.)]:
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
        h.add_haldane(t2)
        h = unit*h
        b = h.get_bands(operator="berry", kpath=[k], write=False)[2]
        kubo = topology.operator_berry_bands(h, k=k)[1]/(2.*np.pi)
        assert np.allclose(b, kubo, rtol=1e-3)


def test_the_vev_of_the_berry_operator_is_the_chern_number():
    """The Berry operator is the curvature over 2 pi, so its expectation
    value over the occupied states is the Chern number"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    assert np.isclose(np.sum(h.get_vev("berry", nk=30)), h.get_chern(nk=30),
            atol=1e-3)
