"""The device path of the general nonlinear conductivity must reproduce the
CPU one.

Under pyqula.gpu.set_gpu(True) src/pyqula/conductivitytk/nonlinearkernel.py
runs the density-matrix recursion compiled with jax, vmapped over the
frequency rows, with the vertices built on the device and the eigenpairs
from htk/eigenvectorsjax.peigh_gpu. The recursion itself is the same
function on both backends, so a wrong vertex hopping, a wrong padding of
the last k-batch or frequency chunk, or a switch that never reached the
device would still give a plausible tensor; these tests diff against the
numpy path instead, and a spy checks that the device eigensolver was
called. On a machine with no GPU they run through jax's CPU backend, which
checks correctness and says nothing about speed.

In single precision the 1/(w1...wn) prefactor cancels Fermi-sea terms of
order one, so the float32 error grows as (t/|w + i delta|)^n and the
tolerance is scaled with it (future_development/nonlinear_response.md,
"Single precision").
"""
import itertools
import warnings

import numpy as np
import pytest

from pyqula import geometry
from pyqula import gpu
from pyqula.conductivitytk import nonlinearkernel as nlk
from pyqula.htk import eigenvectorsjax
from testutils import gpu_backend


def _gapped_honeycomb(m=0.5):
    """Honeycomb lattice with a staggered onsite mass, gap 2m. No
    inversion, so the second order is finite"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(m)
    return h


def _in_plane(order):
    """Every in-plane component of the order-n tensor"""
    return ["".join(c) for c in itertools.product("xy",repeat=order+1)]


def _spy(monkeypatch):
    """Record the precision and the number of k-points of every call of
    the device eigensolver"""
    calls = []
    f = eigenvectorsjax.peigh_gpu
    def spy(hks,**kwargs):
        calls.append((kwargs.get("prec"),len(hks)))
        return f(hks,**kwargs)
    monkeypatch.setattr(eigenvectorsjax,"peigh_gpu",spy)
    return calls


def _device(f):
    """f() under set_gpu(True), with the no-GPU warning of a machine
    without a card silenced"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with gpu_backend(True):
            return f()


@pytest.mark.parametrize("order,frequencies",[(3,(1,2,-1))])
def test_gpu_path_matches_numpy(order,frequencies,monkeypatch):
    """Double precision on the device equals numpy to 1e-12, for a general
    frequency tuple at third order, whose orderings of the fields are all
    distinct. nk=7 with 49 k-points and 5 frequencies
    with k-batches of 15 points and frequency chunks of 3 rows makes the
    device pad both the last k-batch and the last frequency chunk. The
    last chunk holds two different frequencies and one pad row, so taking
    the wrong rows of the padded chunk gives a wrong number; with a
    single real row and its copy as the pad, either slice would agree"""
    h = _gapped_honeycomb()
    kw = dict(order=order,energies=[0.2,0.6,1.0,1.5,2.0],
            frequencies=frequencies,nk=7,delta=0.1,
            components=_in_plane(order))
    (w,s0) = nlk.nonlinear_conductivity(h,**kw)
    s0 = np.array(list(s0.values()))
    assert np.max(np.abs(s0))>1e-2 # not a tensor forced to zero
    calls = _spy(monkeypatch)
    monkeypatch.setattr(nlk,"_device_chunks",lambda *args: (15,3))
    (w,s1) = _device(lambda: nlk.nonlinear_conductivity(h,**kw))
    s1 = np.array(list(s1.values()))
    assert calls==[("double",15)]*3 + [("double",4)] # 49 k-points
    assert np.max(np.abs(s1-s0))<1e-12*np.max(np.abs(s0))
