"""use_kpm=True of the k-resolved DOS is the deprecated spelling of
mode="KPM"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.keywords import PyqulaDeprecationWarning


def test_use_kpm_is_mode_kpm():
    h = geometry.chain().get_hamiltonian()
    kw = dict(nk=4,energies=np.linspace(-2.,2.,11),delta=0.2,write=False)
    np.random.seed(1)
    k0 = h.get_kdos_bands(mode="KPM",**kw)
    np.random.seed(1)
    with pytest.warns(PyqulaDeprecationWarning,match="use_kpm="):
        k1 = h.get_kdos_bands(use_kpm=True,**kw)
    assert np.allclose(np.array(k0),np.array(k1))
    with pytest.raises(TypeError,match="both"):
        h.get_kdos_bands(use_kpm=True,mode="KPM",**kw)
