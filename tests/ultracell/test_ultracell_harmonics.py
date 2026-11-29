"""The harmonic route of the ultracell and the routes that only apply its
matrix to vectors, the KPM and ARPACK.

The harmonic route takes the onsite potential and the exchange field as
functions of position and keeps only their harmonics W_s, so it never builds
the supercell; for the same functions on the same supercell it must give the
matrix of the projection, entry by entry, to rounding. The KPM unfolded
spectral function starts from the kept states of the block q=0, so its
Chebyshev moments must be sum_s w_s T_j(E_s/scale) with E_s and
w_s = sum_m |c_{q=0,m}|^2 from the exact eigenstates of the projection. The
states of ARPACK must be the ones of the dense diagonalization nearest the
energy, and the local density of states built from them the one of those
same dense states.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyqula import geometry, kpm


def fractional(g):
    """Reduced coordinates of a position in the lattice of the geometry g,
    so that a modulation periodic in them is periodic on that supercell"""
    d = g.dimensionality
    A = np.array([g.a1,g.a2,g.a3])[0:d,0:d]
    B = np.linalg.inv(A.T)
    return lambda r: B@np.array(r)[0:d]


SQRT3 = [[2,1],[-1,1]] # the sqrt3 x sqrt3 cell, P and Q not the identity


def modulation(gs,spin):
    """An onsite potential and an exchange field with several harmonics and
    generic phases, so that s and -s enter differently, and an exchange
    field with a y component and a uniform part"""
    x = fractional(gs)
    def V(r):
        y = x(r)
        return 0.15 + 0.3*np.cos(2*np.pi*y[0]+0.2) \
                + 0.1*np.sin(2*np.pi*(y[0]+y[1]))
    def m(r):
        y = x(r)
        return [0.4*np.cos(2*np.pi*y[0]),0.3*np.sin(2*np.pi*y[1]+0.4),0.2]
    return V,(m if spin else None)


def both_routes(model="spinful",nsuper=(5,3),emax=None,window=None,
        rebuild_basis=False):
    """The ultracell of the same modulation by the projection of the
    supercell and by the harmonics, and the supercell itself"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=(model!="spinless"))
    if model!="spinless": h.add_rashba(0.3)
    if model=="nambu": h.setup_nambu_spinor()
    ns = list(nsuper) if np.ndim(nsuper)==1 else nsuper
    hs = h.get_supercell(ns)
    V,m = modulation(hs.geometry,model!="spinless")
    hs.add_onsite(V)
    if m is not None: hs.add_exchange(m)
    kw = dict(emax=emax,window=window,rebuild_basis=rebuild_basis)
    u1 = h.get_ultracell(hs,**kw)
    u2 = h.get_ultracell(ns,onsite=V,exchange=m,**kw)
    return u1,u2,hs


@pytest.mark.parametrize("model",["spinless","spinful","nambu"])
@pytest.mark.parametrize("nsuper",[(5,3),SQRT3])
@pytest.mark.parametrize("emax",[None,0.5])
def test_harmonics_give_the_matrix_of_the_projection(model,nsuper,emax):
    u1,u2,hs = both_routes(model,nsuper,emax=emax)
    nkept = 0
    for kS in [[0.31,0.17,0.],[0.,0.,0.],[0.5,0.83,0.]]:
        H1 = u1.get_hk_gen()(kS)
        H2 = u2.get_hk_gen()(kS)
        assert H1.shape==H2.shape
        nkept += H1.shape[0]
        if H1.shape[0]==0: continue
        assert np.max(np.abs(H1-H2))<1e-13
        # and the sparse matrix is the dense one
        E,U,valid = u2.basis.states(kS)
        Hs = u2.matrix(kS,E,U,valid,sparse=True)
        assert np.max(np.abs(Hs.toarray()-H2))<1e-15
    assert nkept>0
    if emax is None: # every state: the spectrum of the supercell
        kS = [0.31,0.17,0.]
        e1 = eigh(u2.get_hk_gen()(kS),eigvals_only=True)
        e2 = eigh(np.asarray(hs.get_hk_gen()(kS).todense()),
                eigvals_only=True)
        assert np.max(np.abs(e1-e2))<1e-12


def test_cut_keeps_different_numbers_of_states_per_momentum():
    """The comparison above with a cut is only a test of the layout if the
    number of kept states changes from one folded momentum to another"""
    u1,u2,hs = both_routes("spinful",(5,3),emax=0.5)
    E,U,valid = u2.basis.states([0.31,0.17,0.])
    counts = np.sum(valid,axis=1)
    assert len(set(counts.tolist()))>1


@pytest.mark.parametrize("model",["spinless","spinful"])
def test_rebuilt_basis_of_the_harmonics_is_the_one_of_the_projection(model):
    """The uniform part W_0 of the harmonics is the lattice-periodic part
    that the rebuilt basis of the projection takes from the supercell"""
    u1,u2,hs = both_routes(model,(5,3),emax=0.5,rebuild_basis=True)
    for kS in [[0.31,0.17,0.],[0.5,0.83,0.]]:
        H1 = u1.get_hk_gen()(kS)
        H2 = u2.get_hk_gen()(kS)
        assert H1.shape==H2.shape and H1.shape[0]>0
        # the states of a degenerate level of the periodic part can come out
        # rotated, so the invariant is the spectrum of the ultracell
        e1 = eigh(H1,eigvals_only=True) ; e2 = eigh(H2,eigvals_only=True)
        assert np.max(np.abs(e1-e2))<1e-12


def test_a_cosine_has_two_harmonics_and_a_sparse_matrix():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    gs = h.get_supercell([12,1]).geometry
    x = fractional(gs)
    u = h.get_ultracell([12,1],onsite=lambda r: 0.2*np.cos(2*np.pi*x(r)[0]))
    assert u.modulation.nharmonics==2
    kS = [0.3,0.4,0.]
    E,U,valid = u.basis.states(kS)
    Hs = u.matrix(kS,E,U,valid,sparse=True)
    # the diagonal and the blocks of q to q+1 and q-1, 2x2 each, at most
    assert Hs.nnz<=Hs.shape[0]*(1+2*2)
    # the matrix of a constant is the shift of the clean one, and has the
    # one harmonic s=0
    u0 = h.get_ultracell([12,1],onsite=0.1)
    assert u0.modulation.nharmonics==1
    e = eigh(u0.get_hk_gen()(kS),eigvals_only=True)
    assert np.allclose(e,np.sort(E[valid])+0.1,atol=1e-13)


@pytest.mark.parametrize("model",["spinless","spinful"])
@pytest.mark.parametrize("emax",[None,0.6])
def test_kpm_moments_are_the_exact_ones(model,emax):
    """The moments of the KPM unfolding from the harmonics against the
    exact eigenstates of the projection (stage 1), and the spectral
    function of the KPM mode against the series of those exact moments"""
    u1,u2,hs = both_routes(model,(5,3),emax=emax)
    p = np.array([0.13,0.29,0.])
    kS = u2.basis.M@p
    scale,n = 4.,40
    E,U,valid = u2.basis.states(kS)
    H = u2.matrix(kS,E,U,valid,sparse=True)
    b0 = int(np.sum(valid[0]))
    start = np.zeros((H.shape[0],b0)) ; start[0:b0,0:b0] = np.identity(b0)
    mus,w = kpm.factored_moments(H/scale,start,n=n)
    mus = np.sum(w[:,None]*mus,axis=0)
    es,vs = eigh(u1.get_hk_gen()(kS)) # the projection, exact
    ws = np.sum(np.abs(vs[0:b0])**2,axis=0) # weight on q=0
    exact = np.array([np.sum(ws*np.cos(j*np.arccos(es/scale)))
        for j in range(2*n)])
    assert np.isclose(np.sum(ws),b0) # the sum rule of the zeroth moment
    assert np.allclose(mus.real,exact,atol=1e-10*b0)
    assert np.allclose(mus.imag,0.,atol=1e-10*b0)
    # the public KPM mode is the series of these moments, at the scale
    # given, about zero, and at the default one, centered on the spectrum of
    # the ultracell; and the KPM of the dense matrix of the projection
    from pyqula.kpmtk.kernels import jackson_npol
    from pyqula.ultracelltk.observables import kpm_window
    energies,delta = np.linspace(-3.,3.,61),0.05
    for s,uu in [(scale,u2),(None,u2),(scale,u1)]:
        c,sc = (0.,s) if s is not None else kpm_window(H,delta)
        assert sc>=np.max(np.abs(es-c)) # it bounds the spectrum
        npol = jackson_npol(sc,delta)
        exact = np.array([np.sum(ws*np.cos(j*np.arccos((es-c)/sc)))
            for j in range(2*npol)])
        x,ref = kpm.moments_to_dos(exact,scale=sc,x=energies-c)
        out = uu.get_kdos_bands(kpath=[p],energies=energies,delta=delta,
                mode="KPM",scale=s,write=False)
        assert np.allclose(out[2],ref,atol=1e-8)


@pytest.mark.parametrize("route",["projection","harmonics"])
def test_arpack_states_are_the_dense_ones(route):
    """The num_bands states nearest e are those of the dense
    diagonalization, and so is the local density of states from them"""
    from pyqula.ultracelltk.matrix import nearest_eigenstates
    from pyqula.ultracelltk.observables import ultracell_kmesh
    u1,u2,hs = both_routes("spinful",(5,3),emax=1.0)
    u = u1 if route=="projection" else u2
    e,nb,delta,nk = 0.13,6,0.02,2
    ks = ultracell_kmesh(u,nk)
    ref = 0.
    for k in ks:
        es,vs = eigh(u.get_hk_gen()(k))
        order = np.argsort(np.abs(es-e))
        # no degenerate level is split by the cut of nb states
        gap = abs(es[order[nb]]-e) - abs(es[order[nb-1]]-e)
        assert gap>1e-6
        near = np.sort(order[0:nb])
        ea,va,U,valid = nearest_eigenstates(u,k,e,nb)
        assert np.max(np.abs(ea-es[near]))<1e-10
        # the same subspace, whatever the phases of the vectors
        P1 = vs[:,near]@np.conjugate(vs[:,near].T)
        P2 = va@np.conjugate(va.T)
        assert np.max(np.abs(P1-P2))<1e-8
        # the local density of states of these states, by hand
        from pyqula.ultracelltk.matrix import real_space_states
        Phi = real_space_states(u.basis,k,vs[:,near],U,valid)
        lor = delta/((e-es[near])**2+delta**2)/np.pi
        ref = ref + np.abs(Phi)**2@lor
    ref = (ref/len(ks)).reshape(-1,2).sum(axis=1) # the two spins of a site
    x,y,d = u.get_ldos(e=e,delta=delta,nk=nk,num_bands=nb,write=False)
    assert np.allclose(d,ref,atol=1e-8)
    # and with more states than the ultracell has, the dense one
    d0 = u.get_ldos(e=e,delta=delta,nk=nk,write=False)[2]
    dall = u.get_ldos(e=e,delta=delta,nk=nk,num_bands=10**6,write=False)[2]
    assert np.allclose(d0,dall,atol=1e-10)


def test_wrong_inputs_raise():
    u1,u2,hs = both_routes("spinful",(5,3),emax=0.5)
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True)
    with pytest.raises(ValueError,match="harmonic route"):
        h.get_ultracell(hs,onsite=0.1)
    with pytest.raises(ValueError,match="'ED', 'KPM'"):
        u2.get_kdos_bands(kpath=[[0.,0.,0.]],mode="foo",write=False)
    with pytest.raises(NotImplementedError,match="supercell Hamiltonian"):
        u2.get_vev()
    with pytest.raises(NotImplementedError,match="supercell Hamiltonian"):
        u2.get_mean_field_hamiltonian(U=1.)
    with pytest.raises(ValueError,match="num_bands"):
        u2.get_ldos(num_bands=0,write=False)
    hl = g.get_hamiltonian(has_spin=False) # an exchange field needs spin
    with pytest.raises(ValueError,match="exchange"):
        hl.get_ultracell([3,3],exchange=[0.,0.,0.1])
    with pytest.raises(ValueError,match="one value per site"):
        h.get_ultracell([3,3],onsite=[0.1,0.2])
    with pytest.raises(ValueError,match="real"):
        h.get_ultracell([3,3],onsite=lambda r: 0.1j)
