import pytest

from pyqula import geometry
from pyqula import chi


@pytest.mark.parametrize("name", ["static_sz_correlator",
                                  "static_sx_correlator",
                                  "static_sy_correlator"])
def test_static_spin_correlators_need_spin(name):
    """On a spinless Hamiltonian the static Sz correlator returned the
    charge correlator, with no factor 1/4 and no error, while its Sx and
    Sy siblings refused it. All three must refuse it the same way"""
    g = geometry.chain().get_supercell(6)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError, match="needs a spinful Hamiltonian"):
        getattr(chi, name)(h, i=0, j=0)
