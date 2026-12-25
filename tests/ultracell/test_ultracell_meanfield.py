"""The mean field of the ultracell, integration="ultracell" of scftk.

With every state kept, the loop sees the same supercell Hamiltonian in
another basis, so it must converge to the mean field of the supercell
itself, integration="ed", from the same initial guess. Its response to a
weak modulation must be the RPA response about the converged mean-field
state, which chitk computes on the unit cell alone. With a cut, the basis
rebuilt from the lattice-periodic part of the mean field must converge to
the full result as emax grows, and do better than the basis of the clean
unit cell when the mean field has a uniform part.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.ultracelltk.basis import dense


def fractional(g):
    B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T)
    return lambda r: B@np.array(r)


def same_state(u2,h3,k=(0.21,0.33,0.)):
    m2 = dense(u2.hs.get_hk_gen()(np.array(k)))
    m3 = dense(h3.get_hk_gen()(np.array(k)))
    return np.max(np.abs(m2-m3))


@pytest.mark.parametrize("rebuild",[True])
def test_hubbard_every_state_is_the_supercell(rebuild):
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian() # spinful
    hs = h.get_supercell([3,2])
    x = fractional(hs.geometry)
    hs.add_onsite(lambda r: 0.2*np.cos(2*np.pi*x(r)[0]))
    u = h.get_ultracell(hs)
    kw = dict(U=3.0,filling=0.5,mf="antiferro",nk=2,tol=1e-11,verbose=0,
            write=False) # well below the 1e-8 the two engines are held to
    u2,e2 = u.get_mean_field_hamiltonian(return_total_energy=True,
            rebuild_basis=rebuild,**kw)
    h3,e3 = hs.get_mean_field_hamiltonian(return_total_energy=True,
            integration="ed",**kw)
    assert abs(e2-e3)<1e-8
    assert same_state(u2,h3)<1e-7
    m = u2.get_vev(operator="sz",nk=2)
    assert np.min(np.abs(m))>0.3 # an antiferromagnet, not the trivial state
    assert np.max(np.abs(m-h3.get_vev(operator="sz",nk=2)))<1e-7


def test_linear_response_is_the_rpa_about_the_mean_field():
    """A weak potential eps cos(2 pi x1/n) on a gapped honeycomb lattice:
    the change of the occupations, Fourier transformed over the cells, is
    chi V at q=Q, with chi the bare response at U=0 and the RPA response
    about the mean-field state at finite U, on the same k-mesh"""
    from pyqula.chitk.chiAB import chiAB_q
    from pyqula.chitk.densitychi import densitychi_RPA
    n,nk,eps = 4,2,1e-4
    g = geometry.honeycomb_lattice()
    x = fractional(g)
    V = lambda r: eps*np.cos(2*np.pi*x(r)[0]/n)
    for U in [0.,1.0]:
        h = g.get_hamiltonian()
        h.add_sublattice_imbalance(1.0)
        hs = h.get_supercell([n,n])
        hs1 = hs.copy() ; hs1.add_onsite(V)
        u0,u1 = h.get_ultracell(hs),h.get_ultracell(hs1)
        if U==0.:
            dn = u1.get_vev(nk=nk) - u0.get_vev(nk=nk)
            es,chis = chiAB_q(h,energies=[0.],q=[1./n,0.,0.],nk=n*nk,
                    delta=1e-7)
        else:
            kw = dict(U=U,filling=0.5,nk=nk,tol=1e-12,verbose=0,
                    mf="random",write=False)
            np.random.seed(1)
            m1 = u1.get_mean_field_hamiltonian(**kw).get_vev(nk=nk)
            np.random.seed(2)
            m0 = u0.get_mean_field_hamiltonian(**kw).get_vev(nk=nk)
            dn = m1 - m0
            np.random.seed(3)
            hmf = h.get_mean_field_hamiltonian(U=U,filling=0.5,nk=n*nk,
                    tol=1e-12,verbose=0,mf="random",integration="ed",
                    write=False)
            es,chis = densitychi_RPA(hmf,U=U,energies=[0.],q=[1./n,0.,0.],
                    nk=n*nk,delta=1e-7)
        v = np.array([V(r) for r in hs.geometry.r])
        Q,f = u1.get_harmonics(dn)
        Q,fv = u1.get_harmonics(v) # the potential in the same cell gauge
        i = np.where((np.round(Q[:,0]*n)==1)&(np.round(Q[:,1]*n)==0))[0][0]
        pred = np.array(chis[0])@fv[i]
        assert np.max(np.abs(f[i]-pred))<1e-3*np.max(np.abs(pred))
        assert np.max(np.abs(pred))>1e-7 # the response is not empty


def test_cut_rebuilt_basis_converges():
    """The antiferromagnet of graphene under a slow potential, cut at emax:
    the rebuilt basis converges to the full result as emax grows, and does
    better than the basis of the clean unit cell, which misses the uniform
    moment"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    n = 4
    hs = h.get_supercell([n,1])
    x = fractional(g)
    hs.add_onsite(lambda r: 0.3*np.cos(2*np.pi*x(r)[0]/n))
    kw = dict(U=3.0,filling=0.5,mf="antiferro",nk=2,tol=1e-8,verbose=0,
            return_total_energy=True,write=False)
    u0,e0 = h.get_ultracell(hs).get_mean_field_hamiltonian(**kw)
    m0 = u0.get_vev(operator="sz",nk=2)
    err = []
    for emax in [1.0,1.5,2.5]:
        u2,e = h.get_ultracell(hs,emax=emax).get_mean_field_hamiltonian(**kw)
        err.append(abs(e-e0))
        assert e>=e0-1e-8 # the cut cannot go below the full basis
    assert err[0]>err[1]>err[2]
    assert err[2]<1e-3
    u3,e3 = h.get_ultracell(hs,emax=1.0).get_mean_field_hamiltonian(
            rebuild_basis=False,**kw)
    assert abs(e3-e0)>10*err[0]
    m3 = u3.get_vev(operator="sz",nk=2)
    assert np.max(np.abs(m3-m0))>0.1 # the clean basis loses the moment


@pytest.mark.parametrize("emax",[0.5])
def test_sparse_backend_reads_the_density_matrix(emax):
    """The sparse engine of the spinful mean field takes the density matrix
    at the entries it reads, at d and at -d, as csr matrices. They must be
    those of the dense density matrix of the same ultracell states, and,
    with every state kept, those of "ed" on the supercell, with the Fermi
    level of the same filling"""
    from pyqula.scftk import sparsemeanfield
    from pyqula.ultracelltk.basis import FoldedBasis
    from pyqula.ultracelltk.meanfield import (SparseBackend, MeshStates,
            dm_full, smearing)
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_rashba(0.2)
    hs = h.get_supercell([3,2])
    x = fractional(hs.geometry)
    hs.add_onsite(lambda r: 0.3*np.cos(2*np.pi*x(r)[0]))
    hs.add_exchange(lambda r: [0.2*np.sin(2*np.pi*x(r)[0]),0.,0.1])
    hs.turn_sparse()
    hs.ultracell_basis = FoldedBasis(h,hs,emax=emax)
    n = hs.intra.shape[0]
    v = sparsemeanfield.interaction(hs,V1=1.0,
            U=np.ones(len(hs.geometry.r)))
    needed = sparsemeanfield.needed_entries([v],n,blocks=True)
    assert any(d!=(0,0,0) for d in needed) # bonds between supercells
    b = SparseBackend(nk=3,T=1e-7)
    dm,fermi = b.dm_with_fermi(hs,needed,0.5)
    h2 = hs.copy() ; h2.shift_fermi(-fermi)
    full = dm_full(MeshStates(h2,nk=3),list(needed),smearing(1e-7))
    for d,(r,c) in needed.items():
        assert np.max(np.abs(dm[d].toarray()[r,c]-full[d][r,c]))<1e-12
    if emax is None: # the supercell itself
        h3 = hs.copy() ; h3.turn_dense()
        fermi3 = h3.get_fermi4filling(0.5,nk=3,T=1e-7)
        assert abs(fermi-fermi3)<1e-9
        h3.shift_fermi(-fermi3)
        eds = h3.get_density_matrix(ds=list(needed),nk=3,T=1e-7)
        for d,(r,c) in needed.items():
            ed = dense(eds[d])
            assert np.max(np.abs(dm[d].toarray()[r,c]-ed[r,c]))<1e-8
    # the band energy of the shifted Hamiltonian, from the kept states
    hs.shift_fermi(-fermi) # the backend kept the states of hs
    e1 = b.band_energy(hs)
    e2 = SparseBackend(nk=3).band_energy(h2) # recomputed
    assert abs(e1-e2)<1e-10


@pytest.mark.parametrize("spin",[True])
def test_fixed_chemical_potential_every_state_is_the_supercell(spin):
    """With mu= instead of a filling the loop shifts the Hamiltonian by mu
    and solves it, and the energy has no Fermi term; with every state kept
    it must give the mean field and the energy of "ed" on the supercell,
    here spinful, through the sparse engine of the exchange"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian() # spinful
    hs = h.get_supercell([3,2])
    kw = dict(U=2.5,J1=0.3,fermi=0.2,mf="antiferro")
    x = fractional(hs.geometry)
    hs.add_onsite(lambda r: 0.2*np.cos(2*np.pi*x(r)[0]))
    kw.update(nk=3,tol=1e-11,verbose=0,write=False)
    u2,e2 = h.get_ultracell(hs).get_mean_field_hamiltonian(
            return_total_energy=True,**kw)
    h3,e3 = hs.get_mean_field_hamiltonian(return_total_energy=True,
            integration="ed",**kw)
    assert abs(e2-e3)<1e-8
    assert same_state(u2,h3,k=(0.21,0.33,0.))<1e-7


def test_degenerate_level_at_the_fermi_energy_is_filled_as_ed():
    """A spinful chain on a 4-site cell at kS=0 has the levels -2 (two
    states), 0 (four) and 2 (two). A filling of 3/8 needs one electron in
    the four states at zero energy. The Fermi search must be at the
    smearing of the occupations, as the spinful "ed" does: a search at
    T=0 puts the Fermi level at the level, half of it is then occupied,
    and the density matrix holds four electrons. With T=None the
    smearing is delta_dm, and the backend must hold three electrons and
    give the Fermi level and the density matrix of "ed" at that smearing"""
    from pyqula.ultracelltk.basis import FoldedBasis
    from pyqula.ultracelltk.meanfield import SparseBackend
    from pyqula.densitymatrix import full_dm_accumulate_sparse_with_fermi
    h = geometry.chain().get_hamiltonian() # spinful
    hs = h.get_supercell(4)
    hs.ultracell_basis = FoldedBasis(h,hs)
    n = hs.intra.shape[0]
    r,c = np.meshgrid(np.arange(n),np.arange(n),indexing="ij")
    needed = {(0,0,0): (r.ravel(),c.ravel())}
    dm,fermi = SparseBackend(nk=1).dm_with_fermi(hs,needed,3./8)
    m = dm[(0,0,0)].toarray()
    assert abs(np.trace(m).real-3.)<1e-5 # three electrons, not four
    h3 = hs.copy() ; h3.turn_dense()
    ed,fermi3 = full_dm_accumulate_sparse_with_fermi(h3,needed,3./8,nk=1)
    assert abs(fermi-fermi3)<1e-9
    assert np.max(np.abs(m-ed[(0,0,0)]))<1e-5


def test_no_net_moment_with_a_vanishing_u_is_the_supercell():
    """constraints=["no_net_moment"] with U zero on two of the four sites
    and an exchange field in a generic direction: the projection of the
    density matrix takes the mean over every site, so the sparse engine of
    the ultracell computes the onsite spin block of the sites whose block
    the interaction does not read too. The ultracell then gives the
    energy and the Hamiltonian of the supercell "ed". Before, its energy
    was off by 9e-2, and with the onsite blocks of those sites left out
    its Hamiltonian is off by 0.7"""
    h = geometry.chain().get_hamiltonian() # spinful
    hs = h.get_supercell(4)
    x0 = min(r[0] for r in hs.geometry.r)
    def site(r): return int(round(r[0]-x0)) % 4
    W, U = [0.1,-0.15,0.05,0.0], [2.5,0.0,3.0,0.0]
    hs.add_onsite(lambda r: W[site(r)])
    hs.add_exchange([0.6,0.8,1.0])
    u = h.get_ultracell(hs)
    kw = dict(U=lambda r: U[site(r)],filling=0.5,mf="ferro",nk=4,tol=1e-11,mix=0.9,
            verbose=0,write=False,constraints=["no_net_moment"])
    u2,e2 = u.get_mean_field_hamiltonian(return_total_energy=True,**kw)
    h3,e3 = hs.get_mean_field_hamiltonian(return_total_energy=True,
            integration="ed",**kw)
    assert abs(e2-e3)<1e-8
    assert same_state(u2,h3,k=(0.21,0.,0.))<1e-7


@pytest.mark.parametrize("spin,T",[(True,0.02),(False,1e-7)])
def test_fractional_charge_is_the_supercell(spin,T):
    """At a filling that is not a whole number of states of the mesh the
    loop holds the fractional charge, as the supercell does: 4.8 electrons
    per cell (19.2 of 48 states) and 1.65 (6.6 of 20). At T=1e-7 the
    fraction sits in one level. The spinless loop then fills k and -k
    unequally, and the two choices are the same state up to time reversal,
    so the densities are compared and not the Hamiltonians"""
    h = geometry.chain().get_hamiltonian(has_spin=spin)
    n = 6 if spin else 5
    hs = h.get_supercell(n)
    hs.add_onsite(lambda r: 0.5*np.cos(2.*np.pi*r[0]/n))
    kw = dict(filling=0.4,U=2.0,V1=0.4) if spin else dict(filling=0.33,V1=1.0)
    kw = dict(mf="ferro" if spin else "random",nk=4,T=T,mix=0.5,tol=1e-8,
            verbose=0,write=False,return_total_energy=True,**kw)
    np.random.seed(1)
    u2,e2 = h.get_ultracell(hs).get_mean_field_hamiltonian(**kw)
    np.random.seed(1)
    h3,e3 = hs.get_mean_field_hamiltonian(integration="ed",**kw)
    assert abs(e2-e3)<1e-6
    n2,n3 = u2.get_vev(nk=4),h3.get_vev(nk=4)
    assert np.max(np.abs(n2-n3))<1e-6
    assert abs(np.sum(n2)-hs.intra.shape[0]*kw["filling"])<1e-5


def test_expectation_values_of_a_metal_hold_the_charge_of_the_loop():
    """On another k-mesh than the one of the loop a metal holds another
    charge. So the occupations and the moments read without nk must be the
    ones of the filling and of the converged supercell"""
    h = geometry.chain().get_hamiltonian() # spinful
    hs = h.get_supercell(6)
    hs.add_onsite(lambda r: 0.3*np.cos(2*np.pi*r[0]/6))
    u = h.get_ultracell(hs).get_mean_field_hamiltonian(U=1.0,filling=0.3,
            mf="ferro",tol=1e-8,verbose=0,write=False) # a metal
    assert abs(np.sum(u.get_vev())-0.3*12)<1e-6
    m = u.get_vev(operator="sz")
    assert np.max(np.abs(m))>0.1
    assert np.max(np.abs(m-u.hs.get_vev(operator="sz")))<1e-6
