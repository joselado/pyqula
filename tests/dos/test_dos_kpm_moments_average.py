import numpy as np
import pytest

from pyqula import dos
from pyqula import geometry
from pyqula import kpm
from pyqula.klist import kmesh
from pyqula.kpmtk.kernels import jackson_npol


def dos_one_profile_per_k(h,energies,P,nk,delta,scale,ne,ewindow):
    """The KPM DOS with one Chebyshev profile per k-point, averaged over
    k, the route dos_kpm took before it averaged the moments. It draws
    the random vectors in the same order"""
    npol = int(jackson_npol(scale,delta))
    hkgen = h.get_hk_gen()
    ys = []
    for k in kmesh(h.dimensionality,nk=nk):
        (x,y) = kpm.pdos(hkgen(k),scale=scale,npol=npol,ne=ne,P=P,
                x=energies,ewindow=ewindow)
        ys.append(y)
    norm = h.intra.shape[0] if P is None else np.real(np.trace(P))
    return x,np.mean(ys,axis=0)*norm


@pytest.mark.parametrize("case",["total","projected","grid"])
def test_dos_kpm_averages_the_moments(case):
    """The KPM density is linear in the moments, so averaging the moments
    over k before building one profile gives the same DOS as one profile
    per k-point, with the same random vectors"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2) ; h.add_exchange([0.,0.,0.3])
    nk,delta,scale,ne,ewindow = 4,0.05,10.,300,4.
    energies = None if case=="grid" else np.linspace(-4.,4.,101)
    P = None
    if case=="projected": # the first site, both spins
        P = np.zeros(h.intra.shape) ; P[0,0] = P[1,1] = 1.
    np.random.seed(3)
    (x,y) = dos.dos_kpm(h,energies=energies,nk=nk,random=False,
            write=False,delta=delta,scale=scale,ne=ne,ewindow=ewindow,
            operator=P)
    np.random.seed(3)
    (xr,yr) = dos_one_profile_per_k(h,energies,P,nk,delta,scale,ne,ewindow)
    assert np.allclose(x,xr)
    assert np.max(yr)>0.1 # a real signal, not two zeros
    assert np.allclose(y,yr,rtol=0.,atol=1e-10)
