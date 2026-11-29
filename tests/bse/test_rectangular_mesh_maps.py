"""The k-mesh maps of the BSE on a mesh with a different number of points
in each direction.

kernel.qdifference_map (the k-k' differences of the direct term) and
screening.mesh_sum_index (the k+q of the polarizability) do integer
arithmetic on the multi-indices of a regular mesh, and fall back to a
dictionary of rounded k-points otherwise. interaction.regular_mesh decides
which, and it reads the number of points of each direction from the
k-points, so nk=[6,4] takes the integer route as nk=6 does. The two routes
must give the same arrays, and the maps must be what they claim to be:
k_i - k_j = q[iq[i,j]] and k[ikq[i,q]] = k_i + q, modulo a reciprocal
lattice vector.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk import interaction, kernel, screening

MESHES = [("honeycomb", [6, 4]), ("honeycomb", [3, 5]), ("honeycomb", [1, 5]),
          ("honeycomb", [5, 5]), ("chain", [7]), ("cubic", [3, 2, 4])]


def _kpoints(name, nk):
    g = {"honeycomb": geometry.honeycomb_lattice, "chain": geometry.chain,
         "cubic": geometry.cubic_lattice}[name]()
    return np.array(g.get_kmesh(nk=nk), dtype=np.float64)


def _integer(x):
    return np.max(np.abs(x - np.round(x)))


@pytest.mark.parametrize("name,nk", MESHES)
def test_regular_mesh_reads_the_shape(name, nk):
    ks = _kpoints(name, nk)
    shape = interaction.regular_mesh(ks)
    assert shape is not None
    assert int(np.prod(shape)) == len(ks)
    # the trailing directions of one point are dropped, nothing else
    assert list(shape) == list(nk)[:len(shape)]
    assert all(n == 1 for n in nk[len(shape):])


def test_regular_mesh_rejects_points_off_a_mesh():
    ks = _kpoints("honeycomb", [6, 4])
    ks[3, 0] += 0.01
    assert interaction.regular_mesh(ks) is None


@pytest.mark.parametrize("name,nk", MESHES)
def test_the_difference_map_is_the_dictionary_one(name, nk, monkeypatch):
    ks = _kpoints(name, nk)
    qs, iq = kernel.qdifference_map(ks)
    assert len(qs) == len(ks)
    assert _integer(ks[:, None, :] - ks[None, :, :] - qs[iq]) < 1e-10
    monkeypatch.setattr(kernel, "regular_mesh", lambda k: None)
    qs0, iq0 = kernel.qdifference_map(ks)
    assert np.array_equal(iq, iq0)
    assert np.max(np.abs(qs - qs0)) < 1e-14


@pytest.mark.parametrize("name,nk", MESHES)
def test_the_sum_map_is_the_dictionary_one(name, nk, monkeypatch):
    ks = _kpoints(name, nk)
    qs = kernel.qdifference_map(ks)[0]
    ikq = screening.mesh_sum_index(ks, qs)
    assert _integer(ks[ikq] - ks[:, None, :] - qs[None, :, :]) < 1e-10
    monkeypatch.setattr(screening, "regular_mesh", lambda k: None)
    assert np.array_equal(ikq, screening.mesh_sum_index(ks, qs))
