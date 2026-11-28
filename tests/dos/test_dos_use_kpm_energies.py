import numpy as np
import pytest

from pyqula import geometry


def test_the_kpm_dos_is_on_the_energies_asked_for(tmp_path, monkeypatch):
    """h.get_dos(mode="KPM") returns the DOS on the energies asked for. The
    old use_kpm=True used to call the KPM with a window built from
    min(energies) twice and without the energies, so it returned the DOS
    on a grid of its own, spanning [-|min E|,|min E|]. use_kpm= was removed
    on 28 November 2026 and raises a TypeError that names mode='KPM'"""
    monkeypatch.chdir(tmp_path)
    g = geometry.chain().get_supercell(50)
    g.dimensionality = 0
    h = g.get_hamiltonian(is_sparse=True, has_spin=False)
    energies = np.linspace(-1., 3., 41) # not symmetric around zero
    (x, y) = h.get_dos(mode="KPM", energies=energies, delta=0.1, ntries=4,
                       write=False)
    assert np.allclose(x, energies)
    assert y.shape == energies.shape
    for flag in (True, False):
        with pytest.raises(TypeError, match="renamed mode="):
            h.get_dos(use_kpm=flag, energies=energies, write=False)
