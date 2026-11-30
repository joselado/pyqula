"""The 2D and 3D velocity of a Nambu Hamiltonian is refused in its own name.

The velocity in 2D and 3D is built by the Kubo setup of the optical
conductivity, which refuses a Nambu Hamiltonian. get_vev("velocity") on a
BdG Hamiltonian then stopped with "optical conductivity is not implemented",
which names a routine the caller never called."""
import pytest

from pyqula import geometry


@pytest.mark.parametrize("name", ["velocity", "current"])
@pytest.mark.parametrize("lattice", [geometry.honeycomb_lattice,
                                     geometry.cubic_lattice])
def test_nambu_velocity_is_refused_by_name(lattice, name):
    h = lattice().get_hamiltonian()
    h.setup_nambu_spinor()
    with pytest.raises(NotImplementedError, match="velocity"):
        h.get_vev(name, nk=2)
