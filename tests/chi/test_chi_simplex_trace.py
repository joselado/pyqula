"""mode="trace" of the triangle susceptibility is the mean of the diagonal.

The simplex sum is linear in the products of the matrix elements
M^ii_nm(k), so chi_triangle takes the mean over the sites before the
kernel: one component instead of one per site. That has to give the mean
of mode="diagonal", which keeps one component per site, to rounding. We
check it with the sources kernel at T = 0 and delta = 1e-2, on a supercell
with spin-degenerate multiplets.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import chiAB
from pyqula.chitk import simplexchi


def _supercell():
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=True) # spin-degenerate multiplets
    h.add_onsite(0.3)
    return h


def _rel(a,b):
    return np.max(np.abs(a-b))/np.max(np.abs(b))


@pytest.mark.parametrize("kernel",["sources"])
@pytest.mark.parametrize("delta,T",[(1e-2,0.)])
def test_trace_is_the_mean_of_the_diagonal(kernel,delta,T,monkeypatch):
    monkeypatch.setattr(simplexchi,"default_kernel",kernel)
    h = _supercell()
    kw = dict(q=[0.21,0.07,0.],energies=[0.,0.5],nk=4,delta=delta,T=T,
              A="sx",B="sx",integration="triangle")
    diag = np.array(chiAB.chiAB_q(h,mode="diagonal",**kw)[1])
    trace = np.array(chiAB.chiAB_q(h,mode="trace",**kw)[1])
    assert diag.shape==(2,len(h.geometry.r))
    assert trace.shape==(2,)
    ref = np.mean(diag,axis=1)
    assert np.max(np.abs(ref)) > 1e-3
    assert _rel(trace,ref) < 1e-12
