"""The device route of the grid Kubo conductivity must reproduce the CPU
one.

Under pyqula.gpu.set_gpu(True) conductivitytk/kubo.py hands the whole mesh
sum to conductivitytk/kubojax.py: the Bloch sum, the velocity operators,
the eigensolve, the matrix elements and the contraction over frequencies
in one jit per chunk of the k-mesh. A wrong velocity prefactor, a dropped
intracell bond, a transposed v^b_mn, a wrong split of the intraband and
interband weights or a wrong padding of the last chunk would each still
give a plausible tensor, so the test diffs both parts against the CPU
route, and a spy checks that the device route was taken at all. On a
machine with no GPU it runs through jax's CPU backend, which checks
correctness and says nothing about speed.
"""
import warnings

import numpy as np
import pytest

from pyqula import geometry
from pyqula.conductivitytk import kubo
from pyqula.htk import eigenvectors as ev
from testutils import gpu_backend


def test_device_kubo_matches_cpu(monkeypatch):
    """A Haldane model on a 4x4 supercell (n=32, the device threshold) with
    the Fermi level inside the lower band: a finite Hall conductivity in
    the interband part and a finite Drude peak in the intraband part.
    16 k-points in chunks of 5 and 5 frequencies in blocks of 2 make the
    device pad both the last k-chunk and the last frequency block. At
    delta=0 and w=0 every diagonal pair has an infinite resolvent and no
    interband weight, which the device must drop as the CPU does, not turn
    into 0*inf = NaN"""
    pytest.importorskip("jax")
    from pyqula.conductivitytk import kubojax
    g = geometry.honeycomb_lattice().get_supercell(4)
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_onsite(0.8) # the Fermi level inside the lower band
    assert h.intra.shape[0] >= ev.gpu_min_dimension # so it dispatches
    kw = dict(energies=[0.1,0.5,1.0,2.0,3.0],nk=4,delta=0.1)
    _,inter,intra = kubo.optical_conductivity_parts(h,**kw)
    kw0 = dict(energies=[0.],nk=4,delta=0.,intraband=False) # T=0 as well
    s0 = kubo.optical_conductivity(h,**kw0)[1]
    calls = []
    f = kubojax.kubo_sums
    def spy(*args,**kwargs):
        calls.append(len(args[6])) # the number of k-points
        return f(*args,**kwargs)
    monkeypatch.setattr(kubojax,"kubo_sums",spy)
    monkeypatch.setattr(kubojax,"_chunk_sizes",lambda *a: (5,2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore") # no GPU: jax's CPU backend
        with gpu_backend(True):
            _,inter_d,intra_d = kubo.optical_conductivity_parts(h,
                    **kw)
            s0_d = kubo.optical_conductivity(h,**kw0)[1]
    assert calls==[16,16] # one device call for both parts, on the whole mesh
    # the physics is there to compare: a Hall response and a Drude peak
    assert np.max(np.abs(inter[:,0,1].real)) > 1e-2
    assert np.max(np.abs(intra[:,0,0].real)) > 1e-2
    scale = max(np.max(np.abs(inter)),np.max(np.abs(intra)))
    assert np.max(np.abs(inter_d-inter)) < 1e-10*scale
    assert np.max(np.abs(intra_d-intra)) < 1e-10*scale
    assert np.all(np.isfinite(s0)) and np.max(np.abs(s0)) > 1e-2
    assert np.max(np.abs(s0_d-s0)) < 1e-10*np.max(np.abs(s0))
