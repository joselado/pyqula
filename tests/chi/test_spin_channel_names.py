"""The channel= of the spin response kernels is read in any case, as its
kernel= is, and an unknown name still lists the accepted ones."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import kernelchern
from pyqula.chitk import responsewinding as rw


def _magnet():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_zeeman([0., 0., 3.0])
    return h.get_mean_field_hamiltonian(U=8.0, filling=0.5, mf="ferro",
                                        nk=4, tol=1e-8)


def test_channel_names_in_any_case():
    hmf = _magnet()
    zs = np.array([4.5+0.2j]); q = np.array([0.13, 0.27, 0.])
    ref = rw.spin_kernel(hmf, nk=4, channel="raising")[0](zs, q)
    for name in ["Raising", "RAISING"]:
        out = rw.spin_kernel(hmf, nk=4, channel=name)[0](zs, q)
        assert np.max(np.abs(out-ref)) == 0.
    for name in ["Full", "LOWERING"]:
        T, nc = kernelchern._channel(name)
        T0, nc0 = kernelchern._channel(name.lower())
        assert nc == nc0 and np.array_equal(T, T0)


def test_an_unknown_channel_lists_the_accepted_ones():
    with pytest.raises(ValueError, match="'raising', 'lowering', 'full'"):
        kernelchern._channel("rising")
