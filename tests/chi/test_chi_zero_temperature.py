"""At T=0 the response takes step occupations. For an insulator this is
the limit of a temperature far below the gap, where the thermal
occupation of the empty band is negligible."""
import numpy as np

from pyqula import geometry
from pyqula.chi import chiAB


def test_step_occupations_are_the_low_temperature_limit_of_an_insulator():
    """A two-site chain with a staggered onsite energy of 0.4 has a gap of
    0.8, so at T=1e-3 the occupations differ from a step by exp(-400).
    Before, T=0 raised ZeroDivisionError in the kernels."""
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.4)
    kw = dict(mode="matrix", q=[0.3, 0., 0.], nk=10,
              energies=np.array([0., 0.5]), delta=0.05)
    _, c0 = chiAB(h, T=0., **kw)
    _, c1 = chiAB(h, T=1e-3, **kw)
    assert np.max(np.abs(c0)) > 1e-2
    assert np.max(np.abs(c0 - c1)) < 1e-12
