"""chiAB with q=None shares the diagonalization of the k-mesh between the
q of the local response when integration="triangle" is spelled in any
case: chiAB_q reads integration= in any case, so chiAB has to as well,
or the response is right but the mesh is diagonalized twice per q."""
import numpy as np

from pyqula import geometry
from pyqula.chitk import chiAB
from pyqula.chitk import simplexchi


def test_local_response_shares_the_mesh_in_any_case(monkeypatch):
    count = [0]
    eigen = simplexchi._eigen
    def counted(hkgen, ks, batch, vectors):
        for i0, r in eigen(hkgen, ks, batch, vectors):
            count[0] += len(r[0])
            yield i0, r
    monkeypatch.setattr(simplexchi, "_eigen", counted)
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_onsite(0.4)
    h.add_exchange([0., 0., 0.2])
    nk = 4
    kw = dict(energies=[0., 0.5], delta=1e-2, nk=nk, mode="trace")
    out = {}
    for name in ["triangle", "Triangle"]:
        count[0] = 0
        out[name] = np.array(chiAB.chiAB(h, q=None, integration=name, **kw)[1])
        assert count[0] == nk**2
    assert np.max(np.abs(out["Triangle"]-out["triangle"])) == 0.
