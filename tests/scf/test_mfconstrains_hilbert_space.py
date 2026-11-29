import numpy as np
import pytest

from pyqula import geometry
from pyqula.scftk import mfconstrains


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


@pytest.mark.parametrize("name", ["no_magnetism", "no_inplane_magnetism",
                                  "no_offplane_magnetism"])
def test_magnetic_constrains_need_spin(name):
    """On a spinless Hamiltonian the magnetic constrains raised a generic
    NotImplementedError naming neither the constrain nor the missing spin"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    mf = {(0, 0, 0): _dense(h.intra)}
    with pytest.raises(ValueError, match=name+"' needs a spinful"):
        mfconstrains.enforce_constrains(mf, h, [name])


def test_no_normal_term_needs_nambu():
    h = geometry.chain().get_hamiltonian(has_spin=True)
    mf = {(0, 0, 0): _dense(h.intra)}
    with pytest.raises(ValueError, match="no_normal_term' needs a Nambu"):
        mfconstrains.enforce_constrains(mf, h, ["no_normal_term"])
