"""The range of a coupling given as a function, in the classical spin,
Ising and lattice-gas models.

A coupling Jij(r1,r2) is taken on every pair of sites within rcut, the
periodic images folded onto the cell, as the Vr of the mean field. A
crystal does not depend on the cell it is written in, so the energy per
site of a state must be the same in a cell and in a supercell, a function
must give what the same shells given as a list give, and on a large cell
every site of a uniform state must have the same local energy. The old
builder kept the neighboring cells only, so a coupling two cells away on a
small cell was dropped, and on a large cell the pairs depended on where a
site sits in the cell.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.classicalspin import SpinModel
from pyqula.latticegas import LatticeGas
from pyqula.latticeising import LatticeIsing


def tail(r1,r2):
    """A coupling exp(-d), zero at zero distance"""
    d = np.linalg.norm(np.array(r1)-np.array(r2))
    return np.exp(-d) if d>1e-6 else 0.


def second_neighbor(r1,r2):
    """A coupling 0.7 at distance 2 only"""
    d = np.linalg.norm(np.array(r1)-np.array(r2))
    return 0.7*float(abs(d-2.)<1e-6)


def build(model,g,**kwargs):
    """The model on g with a coupling, its energy for a state x of the
    sites (a pattern of +-1), and its local energies"""
    if model=="spin":
        m = SpinModel(g)
        m.add_heisenberg(**kwargs)
        def energy(x):
            m.theta = np.where(np.array(x)>0,0.,np.pi) ; m.phi = 0.*m.theta
            return m.energy()
    elif model=="ising":
        m = LatticeIsing(g)
        m.add_interaction(**kwargs)
        def energy(x):
            m.s = np.array(x,dtype=float)
            return m.get_energy()
    else:
        m = LatticeGas(g)
        m.add_interaction(**kwargs)
        def energy(x):
            m.den = (np.array(x,dtype=float)+1.)/2.
            return m.get_energy()
    return m,energy


MODELS = ["spin","ising","gas"]


@pytest.mark.parametrize("model",["spin"])
def test_a_function_gives_the_shells_of_a_list(model):
    """On the chain of one site, a second-neighbor coupling as a function
    and as the list [0,J2] give the same energy; the old builder dropped
    the function, two cells away"""
    g = geometry.chain()
    x = [1.]
    _,e1 = build(model,g,Jij=second_neighbor)
    _,e2 = build(model,g,Jij=[0.,0.7])
    assert abs(e1(x)-e2(x))<1e-10
    assert abs(e1(x))>0.1 # the coupling is there


@pytest.mark.parametrize("model",MODELS)
def test_cell_and_supercell_give_the_same_energy_per_site(model):
    """An alternating state on the chain written with two and with six
    sites per cell, with an exponential tail up to rcut=4"""
    gs = [geometry.chain().get_supercell(n) for n in (2,6)]
    es = []
    for g in gs:
        _,e = build(model,g,Jij=tail,rcut=4.)
        x = [(-1)**int(round(r[0])) for r in g.r] # alternating
        es.append(e(x)/len(g.r))
    assert abs(es[0]-es[1])<1e-10


@pytest.mark.parametrize("model",["spin"])
def test_a_hopping_generator_is_checked_as_a_function(model):
    """The coupling of a pair is one real number. A HoppingGenerator that
    is imaginary, or that couples a pair from one end only, raises as the
    same coupling written as a function does. The generator path had no
    check, and the models keep only the real part, so the imaginary
    coupling became no coupling and the one-sided one half of a bond"""
    from pyqula.specialhopping import NNG, HoppingGenerator
    g = geometry.chain().get_supercell(2)
    fm = NNG(g,[1.]).f # first neighbors
    imaginary = HoppingGenerator(lambda rs1,rs2: 1j*np.array(fm(rs1,rs2)))
    with pytest.raises(ValueError, match="Jij must be real"):
        build(model,g,Jij=imaginary)
    def forward(rs1,rs2): # from x to x+1 only
        return np.array([[1.*(abs(b[0]-a[0]-1.)<1e-6) for b in rs2]
                         for a in rs1])
    with pytest.raises(ValueError, match="Jij is not reciprocal"):
        build(model,g,Jij=HoppingGenerator(forward))
    _,e = build(model,g,Jij=NNG(g,[1.])) # a real reciprocal one is taken
    assert abs(e([1.,1.]))>0.1
