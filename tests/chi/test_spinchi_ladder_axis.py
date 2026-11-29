import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import spinchi


def _chain():
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0., 0., 0.4])
    h.add_rashba(0.3)
    return h


_kw = dict(energies=np.array([0.3, 0.7]), delta=0.05, nk=20,
           q=[0.13, 0., 0.])


@pytest.mark.parametrize("v", [[1., 0., 0.], [0., 1., 1.], [0., 0., -1.]])
def test_a_quantization_axis_off_z_is_refused(v):
    """spinchi_ladder took v and ignored it: every v gave the S+ S-
    response about z. A v that is not along +z must be refused"""
    with pytest.raises(ValueError, match="v="):
        spinchi.spinchi_ladder(_chain(), v=v, RPA=False, **_kw)


def test_v_along_z_is_the_default():
    a = spinchi.spinchi_ladder(_chain(), RPA=False, **_kw)[1]
    b = spinchi.spinchi_ladder(_chain(), v=[0., 0., 2.], RPA=False, **_kw)[1]
    assert np.max(np.abs(np.array(a) - np.array(b))) < 1e-12
