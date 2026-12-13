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
