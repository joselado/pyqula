"""The non-Hermitian copies of get_bands_nd and get_dos drifted from the
Hermitian originals they were copied from: the bands ignored write and
output_file (so h.get_bands(write=True) wrote nothing where the Hermitian
sibling writes BANDS.OUT) and died with NameError on num_bands, and the
DOS overwrote the caller's mode with 'ED' unconditionally, so a typo was
absorbed silently where the Hermitian twin lists the accepted values."""

import numpy as np
import pytest

from pyqula import geometry


def _nh(n=4):
    """A non-Hermitian chain: a complex onsite, which is what makes the
    spectrum complex and sends h.get_bands down the non-Hermitian path."""
    g = geometry.chain().get_supercell(n)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(0.3j)  # a uniform decay rate: the spectrum is complex
    assert h.non_hermitian
    return h


def test_non_hermitian_dos_refuses_a_mode_it_does_not_implement(tmp_path,
                                                                monkeypatch):
    """Every mode string, typos included, used to return the same ED
    array. The Hermitian twin raises a ValueError listing what it takes;
    an unimplemented mode here must not be silently swapped for another
    one."""
    monkeypatch.chdir(tmp_path)
    h = _nh()
    energies = np.linspace(-2., 2., 10)
    (x, y) = h.get_dos(energies=energies, mode="ED")  # the one that works
    assert len(y) == len(energies)
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="bogus")
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="KPM")
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="KPM")
