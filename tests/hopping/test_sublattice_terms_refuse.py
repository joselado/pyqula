"""`add_sublattice_imbalance` and `add_antiferromagnetism` used to do nothing
at all, silently, on a geometry whose sublattice they could not use -- so a
caller building "a gapped semiconductor" on a triangular lattice got a
gapless metal and no warning."""
import pytest

from pyqula import geometry


def test_a_geometry_with_no_sublattice_is_refused():
    for name in ["chain", "triangular_lattice", "square_lattice"]:
        g = getattr(geometry, name)()
        assert not g.has_sublattice
        h = g.get_hamiltonian()
        with pytest.raises(ValueError, match="no sublattice"):
            h.add_sublattice_imbalance(0.3)
        with pytest.raises(ValueError, match="no sublattice"):
            h.add_antiferromagnetism(0.3)
