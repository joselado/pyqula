"""The split Chern numbers from the corner mesh equal the plaquette route.

get_chern_operator_sign_sector diagonalizes H(k) and P O P once per corner
of the plaquettes on the default mesh of mesh_chern; any other keyword (an
explicit dk among them) takes the general route of mesh_chern with a
filtered os_gen, which diagonalizes every corner four times. With the same
dk the two must give the same Chern number and the same Berry curvature in
BERRY_CURVATURE.OUT, here for the k-dependent mirror operator of a
Kane-Mele layer."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.topologytk.topologicalsector import (
    get_chern_operator_sign_sector, mirror_operator, _sector_chern,
    _hermitian_operator)


def _read():
    return np.genfromtxt("BERRY_CURVATURE.OUT"), \
        float(open("CHERN.OUT").read())


@pytest.mark.parametrize("sign", [1])
def test_corner_mesh_equals_the_plaquette_route(sign):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1) # a Kane-Mele layer, mirror symmetric
    h.add_sublattice_imbalance(0.05)
    op = mirror_operator(h)
    nk = 7
    # the corner mesh is what is tested, not the fallback to the old route
    assert _sector_chern(h, _hermitian_operator(h, op), sign, nk,
                         write=False) is not None
    c0 = get_chern_operator_sign_sector(h, op, sign=sign, nk=nk,
                                        dk=0.5/nk, write=True)
    b0, cf0 = _read()
    c1 = get_chern_operator_sign_sector(h, op, sign=sign, nk=nk, write=True)
    b1, cf1 = _read()
    assert abs(c0 - c1) < 1e-10 and abs(cf0 - cf1) < 1e-10
    assert np.max(np.abs(b0[:, :2] - b1[:, :2])) == 0. # the same k-points
    assert np.max(np.abs(b0[:, 2] - b1[:, 2])) < 1e-8*max(1.,
                                                        np.max(np.abs(b0)))
    assert np.max(np.abs(b0[:, 2])) > 1e-3 # a curvature that is not zero
