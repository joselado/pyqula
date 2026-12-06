"""The grid sum of the response takes the bands of the k-mesh from one
diagonalization shared by every q when the eigenpairs of the mesh fit the
memory budget (chitk.gridchi.cache_fits), and diagonalizes every batch of
k-points at k and at k+q on its own above it. The two are the same sum, so
they must give the same response, for a q on the mesh, a q off it and the
local response that averages over the q of the mesh."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chi import chiAB
from pyqula.chitk import simplexchi


@pytest.mark.parametrize("q", [None, [0.25, 0.5, 0.], [0.1, 0.2, 0.]])
def test_streamed_mesh_gives_the_cached_response(q, monkeypatch):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_exchange([0.2, 0.1, 0.3])
    h.add_onsite(0.2)
    kw = dict(q=q, nk=6, A="sz", B="sz", mode="matrix",
              energies=np.linspace(-1., 2., 7), delta=0.05)
    _, cached = chiAB(h, **kw)
    monkeypatch.setattr(simplexchi, "max_memory_gb", 1e-12) # nothing fits
    _, streamed = chiAB(h, **kw)
    assert np.max(np.abs(cached)) > 1e-2
    assert np.max(np.abs(cached - streamed)) < 1e-12
