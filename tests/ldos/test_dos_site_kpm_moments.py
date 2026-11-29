import numpy as np
import pytest
from scipy.interpolate import interp1d

from pyqula import geometry
from pyqula import klist
from pyqula import kpm
from pyqula import ldos
from pyqula.kpmtk.kernels import jackson_npol


def site_dos_one_profile_per_k(h,energies,orbitals,nk,delta,scale):
    """The site DOS with one Chebyshev profile per k-point and per orbital,
    averaged over k and summed over the orbitals, the route dos_site_kpm
    took before it averaged the moments"""
    h = h.copy() ; h.turn_sparse()
    npol = jackson_npol(scale,delta)
    hk = h.get_hk_gen()
    ks = klist.kmesh(h.dimensionality,nk=nk)
    ds = 0.
    for j in orbitals:
        out = [kpm.ldos(hk(k),i=j,scale=scale,npol=npol,ne=npol*5) for k in ks]
        ds = ds + np.mean([o[1] for o in out],axis=0)
    es = out[0][0]
    return interp1d(es,ds.real,bounds_error=False,fill_value=0.0)(energies)


@pytest.mark.parametrize("nambu",[False,True])
def test_dos_site_kpm_averages_the_moments(nambu):
    """The KPM profile is linear in the moments, so averaging the moments
    over k and over the orbitals of the site before building one profile
    gives the same site DOS as one profile per k-point and per orbital"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_exchange([0.,0.,0.3])
    if nambu:
        h.add_swave(0.2)
        sector = "electron" ; orbitals = [4,5] # site 1, electron part
    else:
        sector = None ; orbitals = [2,3] # site 1, both spins
    energies = np.linspace(-3.,3.,101)
    nk,delta,scale = 3,0.05,10.
    (es,ds) = ldos.dos_site(h,mode="KPM",i=1,energies=energies,nk=nk,
            delta=delta,scale=scale,sector=sector)
    ref = site_dos_one_profile_per_k(h,energies,orbitals,nk,delta,scale)
    assert np.max(ds)>0.1 # a real signal, not two zeros
    assert np.allclose(ds,ref,rtol=0.,atol=1e-10)
