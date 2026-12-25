"""The range of a hopping given as a function or a HoppingGenerator.

A hopping function on a 1D or 2D lattice used to be stored in the
single-cell form, which keeps only the neighboring cells: on the triangular
lattice 4 of the 6 second-neighbor bonds were lost, and on the chain of one
site the second neighbor. The same shells given as a list were complete.
Function, generator and list must give the same Hamiltonian
(future_development/hopping_range.md).
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.specialhopping import NNG


def shells(ds,ts):
    """A hopping function with the value ts[i] at the distance ds[i]"""
    def f(r1,r2):
        d = np.linalg.norm(np.array(r1)-np.array(r2))
        return sum(t*float(abs(d-di)<1e-3) for di,t in zip(ds,ts))
    return f


def bands(h,k):
    return np.linalg.eigvalsh(np.array(h.get_dense().get_hk_gen()(k)))


CASES = [("triangular_lattice",[1.,np.sqrt(3.)])] # second shell two cells away


@pytest.mark.parametrize("name,ds",CASES)
def test_function_and_generator_give_the_shells_of_a_list(name,ds):
    g = getattr(geometry,name)()
    nd = g.neighbor_distances()[0:len(ds)]
    assert np.allclose(nd,ds,atol=1e-6) # the shells of the list
    ts = [1.,0.3,-0.2,0.1][0:len(ds)]
    hl = g.get_hamiltonian(has_spin=False,tij=ts)
    hf = g.get_hamiltonian(has_spin=False,tij=shells(ds,ts))
    hg = g.get_hamiltonian(has_spin=False,tij=NNG(g,ts))
    for k in [np.array([0.13,0.29,0.]),np.array([0.41,0.07,0.])]:
        e = bands(hl,k)
        assert np.max(np.abs(bands(hf,k)-e))<1e-10
        assert np.max(np.abs(bands(hg,k)-e))<1e-10


def test_the_reverse_cell_is_the_adjoint():
    """A Hermitian Hamiltonian from a function stores the hopping to -R as
    the adjoint of the hopping to R, also for a function that is not
    periodic in the lattice, which a build of both directions would turn
    into a Bloch Hamiltonian that is not Hermitian"""
    g = geometry.triangular_lattice()
    def f(r1,r2): # reciprocal, but it depends on the absolute position
        d = np.linalg.norm(r1-r2)
        if abs(d-1.)<1e-3: return 1.+0.5*np.tanh((r1[0]+r2[0])/2.)
        return 0.
    for kw in [dict(),dict(is_sparse=True)]:
        h = g.get_hamiltonian(has_spin=False,tij=f,**kw)
        ms = {tuple(int(x) for x in t.dir):t.m for t in h.hopping}
        assert len(ms)>0
        for d,m in ms.items():
            mr = ms[tuple(-x for x in d)]
            assert np.max(np.abs(np.array(mr.todense() if kw else mr)
                - np.conjugate(np.array(m.todense() if kw else m)).T))==0.
        hk = h.get_hk_gen()([0.13,0.29,0.])
        hk = np.array(hk.todense() if kw else hk)
        assert np.max(np.abs(hk-np.conjugate(hk).T))<1e-12


def test_the_heavy_fermion_chain_is_the_single_cell_model():
    """The one-dimensional topological heavy fermion takes the sign of a
    hopping from the absolute position of the bond, so it is defined by
    the hoppings of the cell 0 to the cell +1 and their adjoint"""
    from pyqula import specialhamiltonian
    h = specialhamiltonian.topological_heavy_fermion_1d()
    g = h.geometry
    r = np.array(g.r)
    def tij(ri,rj): # the function of the model, copied
        r0 = (ri+rj)/2. ; dr = ri-rj ; dr2 = dr.dot(dr)
        if 0.9<dr2<1.1:
            if r0[1]<-0.2: return 1.0
            if r0[1]>0.2: return 0.2
        if 1.9<dr2<2.1 and ri[1]*rj[1]<0.:
            return 0.3 if r0[0]>0. else -0.3
        return 0.
    a1 = np.array(g.a1)
    intra = np.array([[tij(ri,rj) for rj in r] for ri in r])
    inter = np.array([[tij(ri,rj+a1) for rj in r] for ri in r])
    for k in [0.,0.13,0.37]:
        ph = np.exp(2j*np.pi*k)
        m = intra + ph*inter + np.conjugate(ph*inter).T
        hk = np.array(h.get_hk_gen()([k,0.,0.]))
        assert np.max(np.abs(hk-np.conjugate(hk).T))<1e-12
        assert np.max(np.abs(np.linalg.eigvalsh(hk)
            -np.linalg.eigvalsh(m)))<1e-10


def test_a_generator_modulated_in_space():
    """twisted_matrix gives a sparse matrix. Modulated by a function of the
    position, scaled, and added to a dense generator, it has the hopping of
    each pair times the function at its middle"""
    from pyqula.specialhopping import HoppingGenerator,twisted,twisted_matrix
    r = np.array(geometry.honeycomb_lattice().get_supercell(2).r)
    def f(x): return 1.+0.3*x[0]
    t = twisted(ti=0.3)
    exact = np.array([[t(r1,r2)*(2.*f((r1+r2)/2.)+1.) for r2 in r]
                      for r1 in r])
    G = HoppingGenerator(twisted_matrix(ti=0.3))
    D = HoppingGenerator(lambda rs1,rs2: G(rs1,rs2).toarray()) # dense
    m = (2*G.apply(f)+D)(r,r)
    assert np.max(np.abs(m-exact))<5e-5 # hoppings below 1e-5 are dropped


def test_the_interlayer_hopping_is_linear_in_its_amplitude():
    """The interlayer hopping ti (dz/r)^2 exp(-lambi (r-dl)) is proportional
    to ti, so H/ti is the same for a strong and for a weak coupling"""
    from pyqula import specialgeometry
    from pyqula.specialhopping import ILG
    g = specialgeometry.multilayer_graphene(l=[0,1],dz=3.)
    ms = []
    for ti in (0.3,3e-5):
        h = g.get_hamiltonian(has_spin=False,tij=ILG(g,ti))
        ms.append(np.array(h.get_hk_gen()([0.,0.,0.]))/ti)
    assert np.max(np.abs(ms[0]))>1.
    assert np.max(np.abs(ms[0]-ms[1]))<1e-8
