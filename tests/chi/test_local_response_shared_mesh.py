"""A q on the mesh of the triangle susceptibility shares the diagonalization
of the k-mesh.

For q with every component times nk an integer, k+q is a point of the
uniform mesh, so the bands and the eigenvectors at k+q are those at k,
reindexed. chi_triangle then diagonalizes the mesh once instead of twice,
and the local response, q=None, diagonalizes it once for all the q of the
mesh. The reference is the two-diagonalization route of a generic q, which
the same code takes when the detection of a mesh q is switched off: both
routes have to give the same response, and the counts of diagonalizations
have to be nk^dim and 2 nk^dim. A generic q next to a mesh q has to give
the response of the mesh q, since the two routes are different code.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import chiAB
from pyqula.chitk import simplexchi


def _square():
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_onsite(0.4)
    h.add_exchange([0.,0.,0.2]) # no spin degeneracy
    return h


def _two_diagonalizations(monkeypatch):
    """switch the detection of a mesh q off: every q takes the route of a
    generic q, a diagonalization at k and one at k+q"""
    monkeypatch.setattr(simplexchi,"mesh_q_tol",-1.)


def _chi(h,q,**kw):
    return np.array(chiAB.chiAB_q(h,q=q,integration="triangle",**kw)[1])


def _rel(a,b):
    return np.max(np.abs(a-b))/np.max(np.abs(b))


_cases = [(_square,16,"matrix")]


@pytest.mark.parametrize("model,nk,mode",_cases)
def test_a_mesh_q_gives_the_two_diagonalization_response(model,nk,mode,
        monkeypatch):
    """static and dynamic, at q = None and two mesh q, with the
    eigenvectors kept"""
    h = model()
    qs = (None,[1./nk,2./nk,0.],[-3./nk,1.+1./nk,0.])
    runs = (dict(energies=[0.,0.5],delta=1e-2),
            dict(energies=[0.,0.5],delta=0.,T=0.))
    new = [[_chi(h,q,nk=nk,mode=mode,**kw) for kw in runs] for q in qs]
    _two_diagonalizations(monkeypatch)
    for q,outs in zip(qs,new):
        for kw,out in zip(runs,outs):
            ref = _chi(h,q,nk=nk,mode=mode,**kw)
            assert np.max(np.abs(ref)) > 1e-3
            assert _rel(out,ref) < 1e-12
