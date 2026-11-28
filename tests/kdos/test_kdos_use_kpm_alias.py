"""use_kpm=True of the k-resolved DOS was the old spelling of mode="KPM".
Since 28 November 2026 it raises a TypeError that says so"""
import numpy as np
import pytest

from pyqula import geometry


def test_use_kpm_is_refused():
    h = geometry.chain().get_hamiltonian()
    kw = dict(nk=4,energies=np.linspace(-2.,2.,11),delta=0.2,write=False)
    h.get_kdos_bands(mode="KPM",**kw)
    with pytest.raises(TypeError,match="use_kpm=True is mode='KPM'"):
        h.get_kdos_bands(use_kpm=True,**kw)
