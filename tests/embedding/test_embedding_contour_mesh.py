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


def _counted_kernel(monkeypatch):
    """the energies of every call of the simplex kernel, as a list"""
    calls = []
    kernel = simplexdos._vertex_resolvent_blocks
    def counted(sim, esT, energies, delta):
        calls.append([float(e) for e in energies])
        return kernel(sim, esT, energies, delta)
    monkeypatch.setattr(simplexdos, "_vertex_resolvent_blocks", counted)
    return calls


def test_two_broadenings_at_one_energy_keep_two_functions():
    h = _crystal()
    es = [-0.4]
    ref5 = simplexdos.green_triangle(h, es, nk=NK, delta=0.5)
    ref3 = simplexdos.green_triangle(h, es, nk=NK, delta=0.3)
    assert np.max(np.abs(ref5 - ref3)) > 1e-3
    with simplexdos.keep_green_mesh():
        a = simplexdos.green_triangle(h, es, nk=NK, delta=0.5)
        b = simplexdos.green_triangle(h, es, nk=NK, delta=0.3)
    assert np.max(np.abs(a - ref5)) < 1e-13
    assert np.max(np.abs(b - ref3)) < 1e-13


def test_a_call_with_kept_and_new_energies(monkeypatch):
    """only the new energies go to the kernel, and the answer is the one
    of a call outside the block, in the order asked for"""
    h = _crystal()
    delta = 0.4
    ref = simplexdos.green_triangle(h, [0.2, 1.1, -0.7], nk=NK, delta=delta)
    calls = _counted_kernel(monkeypatch)
    with simplexdos.keep_green_mesh():
        simplexdos.green_triangle(h, [-0.7, 0.2], nk=NK, delta=delta)
        out = simplexdos.green_triangle(h, [0.2, 1.1, -0.7], nk=NK,
                                        delta=delta)
    assert calls == [[-0.7, 0.2], [1.1]]
    assert np.max(np.abs(out - ref)) < 1e-13


def test_the_contour_in_the_block_is_the_contour_without_it(monkeypatch):
    """the kept mesh changes how the energies are batched and nothing
    else: the same density matrix, and half of the calls of the kernel,
    since the lower half of the contour repeats the upper half. The four
    Green's functions of the vertical ends of the contour sit where the
    semicircles end, so the block serves them, and without it they are
    four more calls"""
    h = _crystal()
    hv = h.copy()
    hv.add_onsite(lambda r: 1.0 if np.sum(np.abs(r)) < 1e-6 else 0.)
    hv.add_exchange([0.3, -0.2, 0.1])
    eb = embedding.Embedding(h, m=hv)
    eb.gf_mode = "triangle"
    calls = _counted_kernel(monkeypatch)
    kept = np.array(eb.get_density_matrix(delta=1e-2, nk=NK))
    nkept = len(calls)
    import contextlib
    monkeypatch.setattr(simplexdos, "keep_green_mesh",
                        contextlib.nullcontext)
    del calls[:]
    free = np.array(eb.get_density_matrix(delta=1e-2, nk=NK))
    assert len(calls) == 2*nkept + 4
    assert np.max(np.abs(kept - free)) < 1e-13
