import numpy as np
import pytest

from pyqula.htk.eigenvectors import peigvalsh_bloch
from pyqula.specialhamiltonian import NbSe2, TaS2, TaS2_SOC


def _energies(h, n):
    """The energies of h on an nxn mesh shifted by half a step, which has no
    point in common with the mesh a model counts its electrons on"""
    ks = [[(i + .5)/n, (j + .5)/n, 0.] for i in range(n) for j in range(n)]
    return np.array(peigvalsh_bloch(h.get_hk_gen(), ks))


@pytest.mark.parametrize("model", [NbSe2, TaS2, TaS2_SOC])
def test_the_monolayers_are_half_filled(model):
    """The Fermi level of the monolayer models is at half filling, with a van
    Hove singularity close to it, and an infinitesimal charge density wave,
    whose cell is three times larger, moves nothing"""
    h = model(write=False)
    assert abs(np.mean(_energies(h, 300) < 0.) - 0.5) < 2e-3
    top, topc = [np.linalg.eigvalsh(np.array(hi.get_hk_gen()([0., 0., 0.])))[-1]
                 for hi in (h, model(cdw=1e-8, write=False))]
    assert abs(top - topc) < 1e-6
