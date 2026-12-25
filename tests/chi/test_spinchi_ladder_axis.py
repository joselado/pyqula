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


@pytest.mark.parametrize("v", [[1., 0., 0.]])
def test_a_quantization_axis_off_z_is_refused(v):
    """spinchi_ladder took v and ignored it: every v gave the S+ S-
    response about z. A v that is not along +z must be refused"""
    with pytest.raises(ValueError, match="v="):
        spinchi.spinchi_ladder(_chain(), v=v, RPA=False, **_kw)


def test_the_magnon_of_the_ladder_does_not_depend_on_the_axis_of_the_moment():
    """Without spin-orbit coupling the magnon energy is the one of
    time-dependent Hartree-Fock for any direction of the moment. With the
    moment along x, S+ S- couples to the other spin components"""
    h = geometry.bichain().get_hamiltonian()
    seed = h.copy()
    seed.add_exchange([[1., 0., 0.], [-1., 0., 0.]])
    hmf = h.get_mean_field_hamiltonian(U=3., filling=0.5, nk=20, mf=seed,
                                       tol=1e-8)
    q, es = [0.1, 0., 0.], np.linspace(0., 2., 201)
    chis = hmf.get_spinchi_ladder(q=q, energies=es, delta=2e-2)[1]
    peak = es[np.argmax(np.abs(np.trace(np.array(chis), axis1=1,
                                        axis2=2).imag))]
    assert abs(peak - np.min(hmf.get_magnon_energies(q=q).real)) < 0.02
