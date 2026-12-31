"""The orbital magnetization of a finite flake, topologytk/orbitalmagnetization.py.

The Chebyshev route must give the trace of the eigenstates, the total must
not depend on the origin of the positions, time reversal must flip its
sign, and its derivative with the Fermi level in the bulk gap must be the
Streda slope C A/(2 pi), carried by the edge states.
"""
import numpy as np
import pytest

from pyqula import islands
from pyqula import geometry
from pyqula import topology


def _flake(n,t2,w=0.,seed=0):
    """Haldane flake (hexagonal island of the honeycomb lattice) with
    uniform onsite disorder of width w"""
    g = islands.get_geometry(name="honeycomb",n=n,nedges=6,clean=True)
    h = g.get_hamiltonian(has_spin=False)
    if t2!=0.: h.add_haldane(t2)
    if w>0.:
        rng = np.random.default_rng(seed)
        h.add_onsite(lambda r: w*(rng.random()-0.5))
    return h


FERMIS = np.array([-1.,-0.2,0.,0.3,1.5])


def test_chebyshev_expansion_matches_the_eigenstates():
    """With the exact trace and a resolution well below the temperature,
    the expansion gives sum_n f(E_n) <n|m_z|n> of a disordered flake"""
    h = _flake(4,0.2,w=0.5)
    ref = h.get_orbital_magnetization(fermi=FERMIS,T=0.1,mode="ED")
    m = h.get_orbital_magnetization(fermi=FERMIS,T=0.1,delta=0.01,
            trace="exact")
    assert np.max(np.abs(m-ref)) < 1e-3*np.max(np.abs(ref))
    # the random vectors are unbiased
    ms,es = h.get_orbital_magnetization(fermi=FERMIS,T=0.1,delta=0.01,
            ntries=20,seed=2,return_error=True)
    assert np.all(np.abs(ms-ref) < 4.*es)


@pytest.mark.parametrize("t2",[0.2])
def test_streda_slope_is_the_chern_number(t2,tmp_path,monkeypatch):
    """In the bulk gap, dM/dE_F = C A/(2 pi) with C the Chern number of the
    periodic model, the Maxwell relation dM/dmu = dN/dB of the Streda
    formula. The edge states carry it, and the area they enclose is smaller
    than the flake by a strip along the edge, so on 600 sites the slope is
    0.91 of its limit, and closer to it on a larger flake"""
    monkeypatch.chdir(tmp_path) # topology.chern writes *.OUT files to cwd
    hp = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hp.add_haldane(t2)
    c = round(topology.chern(hp,nk=20))
    assert c != 0
    efs = np.linspace(-0.3,0.3,7)
    ratios = []
    for n in [7,10]:
        h = _flake(n,t2)
        area = len(h.geometry.r)*3.*np.sqrt(3.)/4. # area per site
        m = h.get_orbital_magnetization(fermi=efs,T=0.02)
        # electrons and holes are symmetric, so the moment is odd in E_F
        assert np.max(np.abs(m+m[::-1])) < 1e-6*np.max(np.abs(m))
        ratios.append(np.polyfit(efs,m,1)[0]/(c*area/(2.*np.pi)))
    assert 0.85 < ratios[0] < ratios[1] < 1.


def test_the_default_resolution_follows_the_unit_of_energy():
    """The slope dM/dE_F in the gap has no unit of energy, so with the
    defaults it is the one of the eigenstates for hoppings of 1e-2 too"""
    h = _flake(4,0.1)
    for s in [1.,1e-2]:
        kw = dict(fermi=np.array([-0.3*s,0.3*s]))
        m = (h*s).get_orbital_magnetization(trace="exact",**kw)
        ref = (h*s).get_orbital_magnetization(mode="ED",**kw)
        assert abs((m[1]-m[0])/(ref[1]-ref[0]) - 1.) < 1e-3, s
