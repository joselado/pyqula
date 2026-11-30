"""The density-matrix contour of a 3d embedding keeps the mesh of the
tetrahedra and the Green's function of every point between the calls of
green_triangle (simplexdos.keep_green_mesh). The kept mesh is recognized on
the Bloch matrices, so a kept result must never serve another Hamiltonian,
the contour must build one mesh only, and nothing is kept after it."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import embedding
from pyqula.dostk import simplexdos


NK = 4


def _crystal():
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.3)
    h.add_exchange([0.1, 0.05, 0.2])
    return h


def test_a_kept_mesh_never_serves_another_hamiltonian():
    h = _crystal()
    h2 = h.copy()
    h2.add_onsite(0.2)
    es, delta = [-0.4, 0.3], 0.5
    ref = simplexdos.green_triangle(h, es, nk=NK, delta=delta)
    ref2 = simplexdos.green_triangle(h2, es, nk=NK, delta=delta)
    assert np.max(np.abs(ref - ref2)) > 1e-3 # really another function
    with simplexdos.keep_green_mesh():
        a = simplexdos.green_triangle(h, es, nk=NK, delta=delta)
        b = simplexdos.green_triangle(h2, es, nk=NK, delta=delta)
        c = simplexdos.green_triangle(h, es, nk=NK, delta=delta)
        d = simplexdos.green_triangle(h, es, nk=NK+1, delta=delta)
    assert np.array_equal(a, ref) and np.array_equal(c, ref)
    assert np.array_equal(b, ref2)
    assert np.array_equal(d, simplexdos.green_triangle(h, es, nk=NK+1,
                                                       delta=delta))
    assert simplexdos._green_store is None


def test_the_contour_builds_one_mesh_and_keeps_nothing(monkeypatch):
    h = _crystal()
    hv = h.copy()
    hv.add_onsite(lambda r: 1.0 if np.sum(np.abs(r)) < 1e-6 else 0.)
    eb = embedding.Embedding(h, m=hv)
    eb.gf_mode = "triangle"
    built = []
    mesh = simplexdos._GreenMesh
    def counted(*args, **kwargs):
        built.append(1)
        return mesh(*args, **kwargs)
    monkeypatch.setattr(simplexdos, "_GreenMesh", counted)
    dm = np.array(eb.get_density_matrix(delta=1e-2, nk=NK))
    assert len(built) == 1
    assert simplexdos._green_store is None
    assert np.max(np.abs(dm - dm.conj().T)) < 1e-8
    # a contour that raises drops the store too
    def broken(*args, **kwargs):
        raise RuntimeError("stop")
    monkeypatch.setattr(simplexdos, "_green_from_mesh", broken)
    with pytest.raises(RuntimeError):
        eb.get_density_matrix(delta=1e-2, nk=NK)
    assert simplexdos._green_store is None
