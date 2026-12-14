import numpy as np
import pytest

from pyqula import geometry
from pyqula import klist
from pyqula import ldos
from pyqula.kpmtk.kernels import jackson_npol
from pyqula.kpmtk.momenttoprofile import generate_profile


def site_dos_from_eigenstates(h,energies,orbitals,nk,delta,scale):
    """The KPM site DOS built from the exact moments, mu_m = sum_n
    |psi_n(j)|^2 T_m(E_n/scale), T_m(x) = cos(m arccos x), averaged over
    the k-mesh and summed over the orbitals of the site, and evaluated at
    the energies asked for"""
    npol = jackson_npol(scale,delta)
    hk = h.get_hk_gen()
    ks = klist.kmesh(h.dimensionality,nk=nk)
    m = np.arange(2*npol) # npol polynomials give 2 npol moments
    mus = 0.
    for k in ks:
        hkk = hk(k)
        hkk = hkk.toarray() if hasattr(hkk,"toarray") else np.array(hkk)
        (es,ws) = np.linalg.eigh(hkk)
        w = np.sum(np.abs(ws[orbitals,:])**2,axis=0) # weight on the site
        mus = mus + np.cos(np.outer(m,np.arccos(es/scale)))@w
    mus = mus/len(ks)
    return generate_profile(mus,np.array(energies)/scale).real/scale


@pytest.mark.parametrize("nambu",[True])
def test_dos_site_kpm_is_the_series_of_the_exact_moments(nambu):
    """The KPM profile is linear in the moments, so the site DOS is one
    profile of the moments averaged over k and summed over the orbitals of
    the site, evaluated at the energies asked for, the levels included
    (it was interpolated on a grid of 5 npol points, 0.4% off at a peak)"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_exchange([0.,0.,0.3])
    h.add_swave(0.2)
    sector = "electron" ; orbitals = [4,5] # site 1, electron part
    nk,delta,scale = 3,0.01,10.
    levels = np.linalg.eigvalsh(np.array(h.get_hk_gen()([0.,0.,0.])))
    energies = np.sort(np.concatenate([np.linspace(-3.,3.,61),levels]))
    (es,ds) = ldos.dos_site(h,mode="KPM",i=1,energies=energies,nk=nk,
            delta=delta,scale=scale,sector=sector)
    ref = site_dos_from_eigenstates(h,energies,orbitals,nk,delta,scale)
    assert np.max(ds)>1. # a real signal, peaks of a sharp broadening
    assert np.allclose(ds,ref,rtol=0.,atol=1e-9*np.max(ref))
