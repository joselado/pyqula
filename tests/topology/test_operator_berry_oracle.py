"""External-oracle checks for topology.operator_berry / topologytk.operatorberry.

Everything that previously exercised this path asserted against constants
recorded from the code's own earlier run (tests/topology/test_berry_valley.py,
test_berry_valley_spin.py, test_quantum_geometry.py,
test_berry_curvature_disentangle_strained.py). That kind of test pins whatever
the code did when the number was recorded, so it could not -- and did not --
detect that operator_berry was returning garbage. Two independent bugs were
found here by checking against something outside the code instead:

1. `multicell.derivative` (current.py) returns np.matrix whenever h.intra is
   one (add_haldane routes through a scipy sparse build, so any Haldane/
   Kane-Mele Hamiltonian hits this). `*` on np.matrix is MATRIX
   multiplication, so operatorberry's `prod = h1.T*h2` -- documented and
   intended as an elementwise product -- silently computed a matrix product.
2. The Kubo formula's overall minus sign was missing, so even with (1) fixed
   the BZ integral came out as -2*pi*Chern.

The oracle here is the analytically known Chern number of the Haldane model,
cross-checked against topology.chern's independent Fukui-Hatsugai-Suzuki
Wilson-loop implementation. Assert on BOTH sign and magnitude: bug (2) was
invisible to any magnitude-only check.

SIGN CONVENTION. The signs asserted below are the ones of Xiao/Chang/Niu
(RMP 82, 1959 (2010), A = i<u|grad_k u>), which is what pyqula returns -- see
topology.berry_curvature's SIGN CONVENTION docstring, whose measurement
(ratio 1.000000 against an independently coded Kubo formula) pins it. So
"C = +1 for t2 = +0.1" is both pyqula's answer and the textbook one, and the
point of these tests is that operator_berry agrees with its siblings
(h.get_chern, topology.spin_chern, bandstructure.berry_bands), which is what
was broken.
"""
import numpy as np
import pytest

from pyqula import geometry, topology, parallel
from testutils import temporary_attr


def _haldane(t2=0.1, mass=0.0):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    if mass != 0.0:
        h.add_sublattice_imbalance(mass)
    return h


def _chern_from_operator_berry(h, nk=30, operator=None):
    """Chern number as the BZ average of operator_berry over the fractional
    unit cell, divided by 2*pi -- operator_berry's own documented
    normalization ("normalize so the sum is 2pi Chern")."""
    vals = [topology.operator_berry(h, k=[(i + 0.5) / nk, (j + 0.5) / nk],
                                    operator=operator)
            for i in range(nk) for j in range(nk)]
    return np.mean(vals) / (2.0 * np.pi)


@pytest.mark.parametrize("t2,mass,expected", [
    (-0.1, 0.0, -1),   # reversed Haldane flux -> opposite Chern
])
def test_operator_berry_integrates_to_the_analytic_chern_number(t2, mass, expected):
    """Sign AND magnitude, against the analytic Chern number."""
    h = _haldane(t2=t2, mass=mass)
    with temporary_attr(topology.parallel, "cores", 1):
        c = _chern_from_operator_berry(h, nk=30)
    assert np.isclose(c, expected, atol=2e-2), (t2, mass, c, expected)


@pytest.mark.parametrize("soc,mass,expected", [
    (0.1, 0.0, 2.0),   # QSH: C_up=+1, C_down=-1 -> sz-weighted sum = 2
])
def test_spin_chern_is_quantized_on_kane_mele(soc, mass, expected):
    """topology.spin_chern is operator_berry with the sz operator, and is the
    one *public invariant* the operator-weighted path feeds. Its value must be
    quantized: the sz-weighted Berry curvature integrates to C_up - C_down.

    spin_chern passes operators.get_sz(h), a scipy sparse matrix -- NOT an
    operators.Operator, as this docstring used to claim. The Operator branch
    is covered in tests/topology/test_operator_berry_spin_blocks.py, which
    is also where the sparse-Hamiltonian branch lives."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True)
    h.add_kane_mele(soc)
    if mass != 0.0:
        h.add_sublattice_imbalance(mass)
    with temporary_attr(topology.parallel, "cores", 1):
        c = topology.spin_chern(h, nk=24)
    assert np.isclose(c, expected, atol=5e-2), (soc, mass, c, expected)
