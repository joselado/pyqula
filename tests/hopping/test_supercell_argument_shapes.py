"""`h.get_supercell([2,2])` died with a bare IndexError from deep inside the
supercell builder, while `g.get_supercell([2,2])` -- which the builder itself
calls one line earlier -- accepted the same argument.  Only a *scalar* nsuper
was padded to three components.

The opposite mistake was silent: `[2,2,2]` on a 2d Hamiltonian gave a geometry
of 4 cells next to matrices sized for 8, because geometry.get_supercell reads
only the first `dimensionality` components while
multicell.supercell_hamiltonian sizes the blocks by n1*n2*n3.

The oracle throughout is the geometry: the Hamiltonian must accept what its
own geometry accepts, and the two must come out the same size."""
import pytest

from pyqula import geometry


def test_repetitions_along_a_direction_the_lattice_does_not_have_are_refused():
    """[2,2,2] on a 2d lattice used to build a Hamiltonian whose matrices
    were twice the size of its own geometry, and nothing downstream noticed."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(ValueError, match="dimensional"):
        h.get_supercell([2, 2, 2])
    h1 = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="dimensional"):
        h1.get_supercell([2, 2])
