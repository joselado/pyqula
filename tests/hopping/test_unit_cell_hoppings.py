"""multicell.unit_cell_hoppings must describe exactly the cells
multicell.turn_multicell builds.

It was factored out of turn_multicell so that a read-only caller --
htk.kchain.detect_longest_hopping, called once per energy in a decimation
-- can look at a non-multicell Hamiltonian's hoppings without paying
turn_multicell's deepcopy of the whole Hamiltonian, geometry included.
Two places now describe the same cells, so the risk this file guards
against is that they drift apart, which would make detect_longest_hopping
quietly answer a different question from the one it used to.
"""

from pyqula import geometry, multicell
from pyqula.htk.kchain import detect_longest_hopping


def test_detect_longest_hopping_sees_longer_range_hoppings():
    """A second-neighbour chain is the case the fast branch must NOT be
    taken for: get_hamiltonian(tij=...) returns a multicell Hamiltonian,
    and the answer has to be 2, not 1."""
    h = geometry.chain().get_hamiltonian(tij=[1., 0.4])
    assert detect_longest_hopping(h) == 2
