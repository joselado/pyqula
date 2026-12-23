"""set_filling with mode="KPM" puts the Fermi level of the exact route,
up to the resolution of the expansion, also for a spectrum that sits
outside [-5,5] (the KPM route used to read the DOS on that window)."""
import numpy as np

from pyqula import geometry


def test_kpm_and_exact_fermi_levels_agree():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.add_onsite(4.5) # band from 2.5 to 6.5
    he, hk = h.copy(), h.copy()
    he.set_filling(0.3, nk=400, mode="ED")
    hk.set_filling(0.3, nk=400, mode="KPM")
    shift_e = np.real(he.intra[0,0] - h.intra[0,0])
    shift_k = np.real(hk.intra[0,0] - h.intra[0,0])
    assert abs(shift_e - shift_k) < 2e-2 # the resolution of the default expansion
    assert abs(shift_e + 4.5 - 2*np.cos(0.3*np.pi)) < 1e-2 # E(k) = 4.5 - 2 cos(2 pi k)


def test_kpm_with_a_resolution_agrees_with_the_exact_level():
    """delta is the resolution of the expansion. The Fermi level leaves the
    center of the band, so the spectrum of the shifted Hamiltonian reaches
    beyond the one of h"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.set_filling(0.3, nk=100, mode="KPM", delta=0.02)
    assert abs(np.real(h.intra[0,0]) - 2*np.cos(0.3*np.pi)) < 2e-2
