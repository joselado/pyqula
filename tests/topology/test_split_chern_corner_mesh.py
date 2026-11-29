"""The split Chern numbers from the corner mesh equal the plaquette route.

get_chern_operator_sign_sector diagonalizes H(k) and P O P once per corner
of the plaquettes on the default mesh of mesh_chern; any other keyword (an
explicit dk among them) takes the general route of mesh_chern with a
filtered os_gen, which diagonalizes every corner four times. With the same
dk the two must give the same Chern number and the same Berry curvature in
BERRY_CURVATURE.OUT, for a complex Hermitian operator as for s_z, and for
the k-dependent mirror operator."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.topologytk.topologicalsector import (
    get_chern_operator_sign_sector, mirror_operator, _sector_chern,
    _hermitian_operator)


def _model():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_rashba(0.05)
    h.add_exchange([0.03, 0.04, 0.02])
    return h


def _tilted(h):
    """(sx+sy+sz)/sqrt(3), a complex Hermitian operator"""
    ops = [np.array(h.get_operator(s).get_matrix().todense())
           for s in ("sx", "sy", "sz")]
    return sum(ops)/np.sqrt(3.)


def _read():
    return np.genfromtxt("BERRY_CURVATURE.OUT"), \
        float(open("CHERN.OUT").read())


@pytest.mark.parametrize("which", ["sz", "tilted", "mirror"])
@pytest.mark.parametrize("sign", [1, -1])
def test_corner_mesh_equals_the_plaquette_route(which, sign):
    h = _model()
    if which == "mirror": # a Kane-Mele layer, mirror symmetric
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
        h.add_kane_mele(0.1)
        h.add_sublattice_imbalance(0.05)
        op = mirror_operator(h)
    elif which == "tilted": op = _tilted(h)
    else: op = "sz"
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


def test_outside_two_dimensions_the_old_route_answers():
    """A chain keeps the answer (here the refusal) of the general route"""
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_onsite(0.5)
    with pytest.raises(Exception) as e0:
        get_chern_operator_sign_sector(h, "sz", nk=6, dk=1./12, write=False)
    with pytest.raises(type(e0.value)):
        get_chern_operator_sign_sector(h, "sz", nk=6, write=False)
