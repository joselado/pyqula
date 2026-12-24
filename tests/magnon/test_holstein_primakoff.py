"""The linear spin waves of spinwaves.hp_heisenberg, a Holstein-Primakoff
transformation of a ferromagnetic Heisenberg model with spin lengths S_i.

For a coupling J(d) to the site at the lattice vector d and one spin S per
cell, the magnon energy is E(k) = S sum_d J(d) (1 - cos(2 pi k.d)), zero at
k=0, the Goldstone mode of the ferromagnet. The couplings are given as a
function, which on a lattice of one site per cell reaches beyond the
neighboring cells, so a coupling dropped there shows up as a wrong
dispersion. With unequal spins the Goldstone mode at k=0 is the vector
sqrt(S_i), the uniform rotation of every spin.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import spinwaves


def shells(ds,js):
    def f(r1,r2):
        d = np.linalg.norm(np.array(r1)-np.array(r2))
        return sum(j*float(abs(d-di)<1e-3) for di,j in zip(ds,js))
    return f


CASES = [("square_lattice",[1.,np.sqrt(2.),2.],[1.,0.3,-0.1],1.5),
         ("cubic_lattice",[1.,np.sqrt(2.),2.],[1.,0.3,-0.1],1.5)]


@pytest.mark.parametrize("name,ds,js,S",CASES)
def test_the_magnon_dispersion_has_every_coupling(name,ds,js,S):
    g = getattr(geometry,name)()
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(len(g.r))
    sm.hp_heisenberg(fun=shells(ds,js))
    hk = sm.hamiltonian.get_hk_gen()
    fun = shells(ds,js)
    A = np.array([g.a1,g.a2,g.a3])
    n3 = 3 if g.dimensionality==3 else 0
    cells = [np.array([i,j,l]) for i in range(-3,4) for j in range(-3,4)
            for l in range(-n3,n3+1)]
    def exact(k):
        out = 0.
        for c in cells:
            out += S*fun(np.zeros(3),c@A)*(1.-np.cos(2.*np.pi*np.dot(k,c)))
        return out
    for k in [np.zeros(3),np.array([0.13,0.29,0.]),np.array([0.41,0.07,0.22])]:
        if g.dimensionality==2: k[2] = 0.
        e = np.linalg.eigvalsh(np.array(hk(k)))[0]
        assert abs(e-exact(k))<1e-10
    # and the SzSz onsite term of a site is the sum of its couplings, each
    # weighted with the spin length of the other site
    sm = spinwaves.SpinModel(g)
    sm.spins = S*np.ones(len(g.r))
    ons = np.array(sm.szsz(fun=shells(ds,js)))
    total = sum(fun(np.zeros(3),c@A) for c in cells if np.any(c!=0))
    assert abs(ons[0,0]-S*total)<1e-10


def nearest(r1,r2):
    return float(abs(np.linalg.norm(np.array(r1)-np.array(r2))-1.)<1e-3)


@pytest.mark.parametrize("spins",[[2.],[1.,2.5]])
def test_goldstone_mode_for_any_spin_length(spins):
    """A first-neighbor ferromagnetic chain with S=2, and with two unequal
    spins in the cell: the vector sqrt(S_i) is a zero mode of H(k=0)"""
    g = geometry.chain().get_supercell(len(spins))
    sm = spinwaves.SpinModel(g)
    sm.spins = np.array(spins)
    sm.hp_heisenberg(fun=nearest)
    m = np.array(sm.hamiltonian.get_hk_gen()([0.,0.,0.]))
    v = np.sqrt(np.array(spins))
    assert np.linalg.norm(m@v)/np.linalg.norm(v) < 1e-12
    assert np.min(np.linalg.eigvalsh(m)) > -1e-12 # and it is the lowest


def test_magnon_bandwidth_of_the_chain_is_4JS():
    """E(k) = 2 J S (1 - cos 2 pi k), from 0 at k=0 to 4 J S at k=1/2"""
    S = 2.
    sm = spinwaves.SpinModel(geometry.chain())
    sm.spins = S*np.ones(1)
    sm.hp_heisenberg(fun=nearest)
    hk = sm.hamiltonian.get_hk_gen()
    e0,e1 = [np.linalg.eigvalsh(np.array(hk([k,0.,0.])))[0] for k in [0.,0.5]]
    assert abs(e0) < 1e-12
    assert abs(e1-e0-4.*S) < 1e-12


@pytest.mark.parametrize("lattice",["chain","cubic_lattice"])
def test_exchange_anisotropy_between_cells(lattice):
    """A first-neighbor ferromagnet with J S_i.S_j + K_d S^z_i S^z_j, K_d
    different along z, and two unequal spins alternating along x, against
    the matrix written by hand,
    H_ij(k) = delta_ij sum_l (J+K_il) S_l - sqrt(S_i S_j) J sum_R e^{ikR}"""
    g = getattr(geometry,lattice)().get_supercell(
            2 if lattice=="chain" else [2,1,1])
    J,Kx,Kz,(S0,S1) = 0.7,0.3,0.45,(1.,2.5)
    def aniso(r1,r2):
        d = np.abs(np.array(r1)-np.array(r2))
        return nearest(r1,r2)*(Kz if d[2]>0.5 else Kx)
    sm = spinwaves.SpinModel(g)
    sm.spins = np.array([S0,S1])
    sm.hp_heisenberg(fun=lambda r1,r2: J*nearest(r1,r2),k=aniso)
    hk = sm.hamiltonian.get_hk_gen()
    for k in [np.zeros(3),np.array([0.13,0.29,0.37])]:
        ons = [2*(J+Kx)*S1,2*(J+Kx)*S0] # the two neighbors along x
        if lattice=="cubic_lattice": # four neighbors with the same spin
            c = np.cos(2.*np.pi*k)
            ons = [o + 2*(J+Kx)*S + 2*(J+Kz)*S - 2*J*S*(c[1]+c[2])
                    for (o,S) in zip(ons,(S0,S1))]
        else: k = np.array([k[0],0.,0.])
        off = np.sqrt(S0*S1)*J*2.*np.cos(np.pi*k[0]) # both ways to cross
        exact = np.linalg.eigvalsh(np.array([[ons[0],-off],[-off,ons[1]]]))
        e = np.linalg.eigvalsh(np.array(hk(k)))
        assert np.max(np.abs(e-exact))<1e-10
