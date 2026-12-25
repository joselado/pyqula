"""The Nambu (BdG) ultracell and its mean field.

The cut of a BdG Hamiltonian is |E|<=emax from its zero, the window
(-emax,emax) on the BdG levels, and the BdG states below -emax are frozen,
with their anomalous part. Particle-hole symmetry maps the frozen states at
kS to the dropped ones at -kS, so the kept space is closed under it over a
mesh closed under -k. With every state kept the mean field is that of "ed"
on the supercell, and a uniform paired state is exact for any emax, since
the rebuilt basis is then made of the eigenstates of the whole Hamiltonian.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyqula import geometry
from pyqula.klist import kmesh
from pyqula.ultracell import Ultracell
from pyqula.ultracelltk.basis import FoldedBasis, dense
from pyqula.ultracelltk.meanfield import SparseBackend, frozen_entries


def fractional(g):
    B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T)
    return lambda r: B@np.array(r)


def same_state(u2,h3,k=(0.37,0.,0.)):
    m2 = dense(u2.hs.get_hk_gen()(np.array(k)))
    m3 = dense(h3.get_hk_gen()(np.array(k)))
    return np.max(np.abs(m2-m3))


def nambu_chain(n=6,v=0.3):
    """A spinful chain with the Nambu degree of freedom and its supercell
    of n cells, under a potential periodic on it"""
    h = geometry.chain().get_hamiltonian()
    h.setup_nambu_spinor()
    hs = h.get_supercell(n)
    if v!=0.: hs.add_onsite(lambda r: v*np.cos(2*np.pi*r[0]/n+0.3))
    return h,hs


def pairing_model():
    """Graphene with Haldane and Rashba couplings, an exchange field and a
    sublattice imbalance, so with neither inversion nor time reversal,
    under a modulated s-wave pairing and potential on a 3x2 cell"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_haldane(0.1)
    h.add_rashba(0.2)
    h.add_exchange([0.1,0.2,0.3])
    h.add_sublattice_imbalance(0.15)
    h.setup_nambu_spinor()
    hs = h.get_supercell([3,2])
    x = fractional(hs.geometry)
    hs.add_swave(lambda r: 0.2 + 0.1*np.cos(2*np.pi*x(r)[0]))
    hs.add_onsite(lambda r: 0.2*np.sin(2*np.pi*x(r)[1]))
    return h,hs


@pytest.mark.parametrize("rebuild",[True])
def test_nambu_cut_is_closed_under_particle_hole_symmetry(rebuild):
    """On a model without inversion, the ultracell spectrum at kS is minus
    the one at -kS, with the same number of kept states, and the states
    frozen at kS are as many as those dropped at -kS. Over a mesh closed
    under -k, the electron and hole occupations of every site add up to
    two, one per Nambu pair, with the cut and a chemical potential"""
    h,hs = pairing_model()
    u = Ultracell(h,hs,emax=1.,rebuild_basis=rebuild)
    n = hs.intra.shape[0]
    kS = np.array([0.23,0.41,0.])
    e1 = eigh(u.get_hk_gen()(kS),eigvals_only=True)
    e2 = eigh(u.get_hk_gen()(-kS),eigvals_only=True)
    assert 0<len(e1)<n and len(e1)==len(e2)
    assert np.max(np.abs(e1+e2[::-1]))<1e-10
    f1 = np.sum(u.basis.states(kS,frozen=True)[5])
    f2 = np.sum(u.basis.states(-kS,frozen=True)[5])
    assert f1>0 and f1==n-len(e2)-f2 # frozen at kS, dropped at -kS
    hc = hs.copy() ; hc.shift_fermi(-0.1) # -mu on electrons, +mu on holes
    hc.turn_sparse()
    hc.ultracell_basis = FoldedBasis(h,hc,emax=1.)
    hc.ultracell_basis.rebuild = rebuild
    dm = SparseBackend(nk=2,T=1e-7).dm(hc,
            {(0,0,0): (np.arange(n),np.arange(n))})
    occ = np.real(dm[(0,0,0)].diagonal())
    assert np.max(np.abs(occ.reshape(-1,4).sum(axis=1)-2.))<1e-10


@pytest.mark.parametrize("fixed_mu",[False])
def test_nambu_mean_field_every_state_is_the_supercell(fixed_mu):
    """An attractive U on a chain under a modulated potential, with every
    state kept: the BdG mean field of the ultracell, at a filling (the
    Fermi level of the paired state, from the electrons in their own basis),
    is that of "ed" on the supercell from the same guess. Its dressed
    charge response, which sums over every state of the mesh of the loop,
    is then served and is the one of "ed" too, and with a cut it is
    refused"""
    from pyqula.scftk.superscf import pairing_amplitude
    h,hs = nambu_chain(v=0.3)
    kw = dict(U=-2.5,mf="swave",nk=3,tol=1e-11,verbose=0,write=False)
    if fixed_mu: kw["fermi"] = -1.2
    else: kw["filling"] = 0.28 # 10 of 36 states, in a gap of the chain
    u2,e2 = Ultracell(h,hs).get_mean_field_hamiltonian(
            return_total_energy=True,**kw)
    h3,e3 = hs.get_mean_field_hamiltonian(return_total_energy=True,
            integration="ed",**kw)
    assert abs(e2-e3)<1e-8
    assert same_state(u2,h3)<1e-7
    assert pairing_amplitude(u2.hs)>0.05 # a paired state
    kwr = dict(q=[0.5],energies=[0.3],delta=1e-3) # on the mesh of the loop
    c2 = u2.hs.get_densitychi_RPA(**kwr)[1][0]
    c3 = h3.get_densitychi_RPA(**kwr)[1][0]
    assert np.max(np.abs(c3))>1e-3
    assert np.max(np.abs(c2-c3))<1e-4*np.max(np.abs(c3))
    # with a cut the states outside it do not respond, so the pairing is
    # not a fixed point of the sum of the response, which is refused
    u4 = Ultracell(h,hs,emax=1.5).get_mean_field_hamiltonian(**kw)
    assert pairing_amplitude(u4.hs)>0.05
    with pytest.raises(NotImplementedError):
        u4.hs.get_densitychi_RPA(**kwr)


@pytest.mark.parametrize("fixed_mu",[False])
def test_uniform_pairing_with_a_cut_is_the_supercell(fixed_mu):
    """A uniform attractive U at zero modulation, cut at |E|<=1.5, which
    freezes the BdG states of the top of the band. The rebuilt basis is
    made of the eigenstates of the whole Hamiltonian, so the cut is exact,
    and the pairing and the energy are those of "ed" on the supercell. The
    frozen states carry a sizable anomalous part, so the agreement needs
    it"""
    h,hs = nambu_chain(v=0.)
    kw = dict(U=-2.5,mf="swave",nk=3,tol=1e-11,verbose=0,write=False)
    if fixed_mu: kw["fermi"] = -1.2
    else: kw["filling"] = 0.28
    u2,e2 = Ultracell(h,hs,emax=1.5).get_mean_field_hamiltonian(
            return_total_energy=True,**kw)
    h3,e3 = hs.get_mean_field_hamiltonian(return_total_energy=True,
            integration="ed",**kw)
    assert abs(e2-e3)<1e-8
    assert same_state(u2,h3)<1e-7
    assert u2.window==(-1.5,1.5)
    b = u2.basis # the BdG states of the converged periodic part
    ks = kmesh(1,nk=3)
    frozen = [b.states(k,frozen=True)[4] for k in ks]
    kept = sum(np.sum(b.states(k)[2]) for k in ks)
    assert sum(f.shape[2] for f in frozen)>0 and kept>0
    n = u2.hs.intra.shape[0]
    i = np.arange(n//4) # the anomalous entries of every site
    r = np.concatenate([4*i,4*i,4*i+1,4*i+1])
    c = np.concatenate([4*i+2,4*i+3,4*i+2,4*i+3])
    fz = frozen_entries(b,ks,frozen,{(0,0,0): (r,c)})[(0,0,0)]
    assert np.max(np.abs(fz))>1e-3


def test_expectation_values_with_nambu_are_the_supercell():
    """The occupation, the three spin components and the s-wave pairing per
    site under a modulated pairing and potential, against hs.get_vev(). An
    electron counts once, so a wrong part of the hole states is seen in the
    occupation and the moment, and the pairing needs the anomalous part"""
    h,hs = pairing_model()
    u = Ultracell(h,hs)
    for op in [None,"sx","sy","sz","spair"]:
        v1 = u.get_vev(operator=op,nk=2)
        v2 = hs.get_vev(operator=op,nk=2)
        assert np.max(np.abs(v2))>1e-3
        assert np.max(np.abs(v1-v2))<1e-10


def test_expectation_values_with_frozen_bdg_states():
    """A paired unit cell at zero modulation, whose BdG states are those of
    the supercell, so the cut |E|<=emax is exact and the states below -emax
    carry most of the occupation. With emax below the gap no state is kept.
    A global phase of the pairing is a gauge: the pairing amplitude turns
    with it and the normal expectation values stay"""
    def model(phase):
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_rashba(0.2)
        h.add_exchange([0.1,0.2,0.3])
        h.add_onsite(0.4)
        h.add_swave(0.6*np.exp(1j*phase))
        return h,h.get_supercell([2,1])
    phase = 0.7
    (h,hs),(h0,hs0) = model(phase),model(0.)
    for emax,kept in [(1.2,True),(0.05,False)]:
        u,u0 = Ultracell(h,hs,emax=emax),Ultracell(h0,hs0,emax=emax)
        es = [eigh(u.get_hk_gen()(k),eigvals_only=True) if kept else []
                for k in kmesh(2,nk=2)]
        assert (sum(len(e) for e in es)>0)==kept
        for op in [None,"sy","sz","spair"]:
            v1 = u.get_vev(operator=op,nk=2)
            v2 = hs.get_vev(operator=op,nk=2)
            assert np.max(np.abs(v2))>1e-3
            assert np.max(np.abs(v1-v2))<1e-10
            turn = np.exp(-1j*phase) if op=="spair" else 1.
            v0 = u0.get_vev(operator=op,nk=2)
            assert np.max(np.abs(v1-turn*v0))<1e-10
