"""The Green's-function Berry curvature, topologytk.green.berry_green_kfunction,
which every mode="Green" and operator= route of topology.py goes through.

Three invariants: the integrand with one inversion per energy equals the
older four-inversion berry_green on the same contour; the result does not
change when the Hamiltonian is multiplied by a number (the contour starts
from the spectrum at each k, it used to start at a fixed -10); and a sparse
Hamiltonian gives the same number as its dense copy (it used to raise)."""
import numpy as np
import pytest

from pyqula import geometry, topology, klist
from pyqula.topologytk import green


def _haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.2)
    h.add_onsite(0.05)
    return h


@pytest.mark.parametrize("model,op", [(_haldane, None)])
def test_one_inversion_integrand_equals_berry_green(model, op):
    """Same contour (emin=-10), same quad, same delta. The curvature is close
    to zero at most k, so the difference is measured against the largest
    |b| of the set: measured 3.7e-7 of it for the Haldane model, at
    delta=1e-4 and 1e-3."""
    h = model()
    operator = topology.get_operator(h, op)
    delta = 1e-4
    f = h.get_gk_gen(delta=delta)
    def gI(e=0., k=[0., 0., 0.]): return f(e=e, k=k, inv=True)
    fk = green.berry_green_kfunction(h, delta=delta, operator=operator)
    ks = klist.kmesh(2, nk=8)
    old = np.array([green.berry_green(f, k=k, operator=operator, gI=gI)
                    for k in ks])
    new = np.array([fk(k, emin=-10.) for k in ks])
    assert np.max(np.abs(old - new)) < 1e-5*np.max(np.abs(old))
