"""The Fermi level of a Bogoliubov-de Gennes mean field at a filling under
the quasi-Newton solvers (scftk.superscf.BdGFermiLevel). Broyden mixing
and the scipy solvers take the offset x of the chemical potential as one
more entry of their vector and fit a model of the map from that vector to
the next one, so the step of x has to be a function of the vector alone.
The plain loop keeps its adaptive gain and its give-up, which depend on
the history of the loop."""
import numpy as np

from pyqula import geometry
from pyqula.scftk import superscf
from pyqula.superconductivity import get_eh_sector
from pyqula import algebra


def test_pairing_amplitude_is_the_largest_anomalous_entry():
    """The pairing amplitude read from the Nambu indices directly, against
    the anomalous block of the reordered matrix, on a Hamiltonian with
    hoppings between cells and several sites"""
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
            has_spin=True)
    h.setup_nambu_spinor()
    h.add_pairing(mode="dx2y2", delta=0.3)
    h.add_swave(0.1)
    ref = 0.
    for m in h.get_dict().values():
        a = get_eh_sector(algebra.todense(m), i=0, j=1)
        ref = max(ref, float(np.max(np.abs(a))))
    assert ref > 0.1
    assert abs(superscf.pairing_amplitude(h)-ref) < 1e-14
