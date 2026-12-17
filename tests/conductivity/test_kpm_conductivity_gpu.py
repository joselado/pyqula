"""The device kernel of the KPM Kubo conductivity must reproduce the CPU one.

kpmtk/doublemomentsjax.py writes the double Chebyshev moments
Tr[v_a T_n(H) v_b T_m(H)] of conductivitytk/kpmkubo.py out again in jax, with
H and the velocities in ELL form, the right set in blocks and the left set in
strips. A wrong slot of the pattern, a misplaced block or a padded column
that is not zero would still give a plausible spectrum, so the raw moments
of the two backends are compared instead. A spy checks that
pyqula.gpu.set_gpu(True) reaches the device kernel, since a switch that never
took effect would give the right answer on the CPU.

It runs through jax's CPU fallback on a machine with no GPU, which checks
correctness and says nothing about speed; the measurements on a card are in
future_development/kpm_optical_conductivity.md.
"""
import warnings

import numpy as np
import pytest

from pyqula import geometry
from pyqula.conductivitytk import kpmkubo
from pyqula.kpmtk import doublemomentsjax
from testutils import gpu_backend


def _disordered_haldane(seed=1):
    """Haldane model (t2=0.2) in a 6x6 supercell, 72 orbitals, with onsite
    disorder of width 0.3: complex hoppings, two directions of current, and
    more orbitals than one block of 64 basis vectors of the exact trace"""
    rng = np.random.default_rng(seed)
    g = geometry.honeycomb_lattice().get_supercell(6)
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.2)
    h.add_onsite(0.3*(rng.random(len(g.r))-0.5))
    return h


# double: the device equals the CPU to rounding. single: the 72 rows are
# padded to 256, a whole number of chunks of the complex64 product, and a
# padding that is not zero would change the moments at order one
@pytest.mark.parametrize("kpm_prec,memory,tol",
        [("double",4.6e-3,1e-10),("single",8.6e-3,1e-5)])
def test_device_moments_equal_the_cpu_ones(kpm_prec,memory,tol,monkeypatch):
    st = kpmkubo._Setup(_disordered_haldane(),nk=2,npol=17)
    # a budget that splits both sets into blocks, the last one padded
    width = doublemomentsjax.Pattern(st.ops.row,st.ops.col,st.ops.n).width
    Bl,Br = doublemomentsjax.block_sizes(st.ops.n,64,len(st.dirs),width,
            st.M,memory,kpm_prec)
    assert 1<Bl<Br<st.M and st.M%Br!=0
    kw = dict(trace="exact",memory=memory)
    (cpu,) = list(kpmkubo.moments(st,**kw))
    calls = []
    f = doublemomentsjax.vector_moments
    def spy(*args,**kwargs):
        calls.append(1)
        return f(*args,**kwargs)
    monkeypatch.setattr(doublemomentsjax,"vector_moments",spy)
    with warnings.catch_warnings(): # no GPU on this machine
        warnings.simplefilter("ignore")
        with gpu_backend(True):
            (dev,) = list(kpmkubo.moments(st,kpm_prec=kpm_prec,**kw))
    # 4 k-points, 72 basis vectors in blocks of 64 and 8
    assert len(calls)==8
    assert np.allclose(dev,cpu,rtol=0.,atol=tol*np.max(np.abs(cpu)))
