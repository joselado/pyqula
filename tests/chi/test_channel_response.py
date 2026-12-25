"""The static response of a Nambu (Bogoliubov-de Gennes) Hamiltonian
against the finite difference of the expectation value it describes.

The oracle is the expectation value of the electron part of the operator,
summed with f(E) over every BdG state of the same k-mesh in plain numpy and
differentiated in the field that couples to it, at fixed pairing. The
static q=0 response must equal that derivative, which stays finite for the
charge of a gapped superconductor and goes to the Yosida value for the
spin.

The dressed responses are tested on an attractive Hubbard chain in a Zeeman
field of a generic direction, whose pairing comes from the mean-field loop.
There the oracle is the same derivative with the loop converged again in
every field, so with the pairing, the magnetization and the Hartree shift
free to respond: the dressed response of a superconductor has to couple the
charge, the spin and the pairing on every site to equal it.

The test of the normal magnet is the same derivative for a doped
ferromagnet without the Nambu spinor, where the charge and the spin have to
be dressed together. The next test is the derivative of a loop that holds
its filling, which holds the number of electrons in a uniform field. The
last one is the conservation of the charge of a superconductor, which
needs a mean-field loop that sums over the k-mesh as the response does."""
import functools
import numpy as np
import pytest
from pyqula import geometry, algebra, operators


NK = 300


def _superconducting_chain(mu=0.,bz=0.):
    """Gapped s-wave chain: onsite 0.4 + mu, Zeeman bz along z, pairing 0.3"""
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_onsite(0.4+mu)
    if bz!=0.: h.add_exchange([0.,0.,bz])
    h.setup_nambu_spinor()
    h.add_swave(0.3)
    return h


def _matrix(h,name):
    return np.array(algebra.todense(h.get_operator(name).get_matrix()))


def _expectation(h,op,T):
    """(1/nk) sum_k sum_a f(E_a) <a|op|a> on the mesh of the response"""
    hk = h.get_hk_gen()
    out = 0.
    for k in h.geometry.get_kmesh(nk=NK):
        es,ws = np.linalg.eigh(np.array(algebra.todense(hk(k))))
        f = 0.5*(1.-np.tanh(0.5*es/T))
        out += np.sum(f*np.real(np.einsum("ia,ij,ja->a",ws.conj(),op,ws)))
    return out/NK


def test_charge_response_is_the_compressibility():
    """chi_nn(q=0,w=0) of a gapped superconductor equals dn/dmu at fixed
    pairing, which stays finite while the gap suppresses f'(E)"""
    T,dv = 0.02,1e-5
    h = _superconducting_chain()
    el = _matrix(h,"electron") # n, the electron weight of each state
    nv = [_expectation(_superconducting_chain(mu=s*dv),el,T)
            for s in (1.,-1.)]
    dndv = (nv[0]-nv[1])/(2*dv) # the field is the onsite energy
    (_,chi) = h.get_chi(q=[0.],energies=[0.],nk=NK,delta=1e-9,T=T)
    assert dndv < -0.1 # a finite compressibility
    assert abs(chi[0].real-dndv) < 1e-6*abs(dndv)


def test_spin_response_is_the_yosida_value():
    """chi_zz(q=0,w=0) of a gapped singlet superconductor equals the
    derivative of the magnetization in a Zeeman field at fixed pairing, the
    Yosida value, which the gap suppresses"""
    T,db = 0.1,1e-5
    h = _superconducting_chain()
    sz = _matrix(h,"sz")@_matrix(h,"electron")/2. # Sz of the electrons
    mv = [_expectation(_superconducting_chain(bz=s*db),sz,T)
            for s in (1.,-1.)]
    dmdb = (mv[0]-mv[1])/(2*2*db) # add_exchange(bz) adds 2 bz Sz
    (_,chi) = h.get_spinchi_full(RPA=False,q=[0.],energies=[0.],nk=NK,
            delta=1e-9,T=T)
    assert dmdb < -0.01 # thermal quasiparticles at T = gap/3
    for i in range(3): # xx, yy and zz, by spin rotation invariance
        assert abs(chi[0][i,i].real-dmdb) < 1e-6*abs(dmdb)


# the attractive chain of the dressed tests: U, temperature, k-mesh, and a
# Zeeman field (in units of add_exchange) along no axis, so that the three
# spin components and the sign of sy are tested
U,TS,NKS = -2.0,0.1,60
B0 = np.array([0.06,0.09,0.08])
EDIR = np.array([0.3,-0.5,0.8])/np.linalg.norm([0.3,-0.5,0.8])


def _attractive(mu=0.,b=B0,ncell=1,field=None,inequivalent=False):
    """Self-consistent s-wave state of the chain with U<0, onsite 0.4 + mu
    and the Zeeman field b; field is a matrix added to the Nambu
    Hamiltonian before the loop. With inequivalent, the two sites of the
    doubled cell have different onsite energies, 0.3 and 0.5, and a
    different U, -2.4 and -1.8.

    fermi=0. holds the chemical potential, and the response of such a
    state is the one at a fixed chemical potential, the limit q -> 0 of
    the response at finite q. A loop that holds the filling gives another
    derivative at q=0, chi_ab - chi_an chi_nb / chi_nn, which the response
    of that loop returns (test_loop_at_fixed_filling_holds_the_number);
    for the spin of this state the two differ by 2.8e-6 of 0.0166, above
    the tolerance of the tests"""
    g = geometry.chain()
    if ncell>1: g = g.get_supercell(ncell)
    h = g.get_hamiltonian(has_spin=True)
    x0 = np.mean(g.r[:,0]) # between the two sites of the doubled cell
    def side(r): return np.sign(r[0]-x0) if inequivalent else 0.
    h.add_onsite(lambda r: 0.4+mu+0.1*side(r))
    h.add_exchange(list(b))
    h.setup_nambu_spinor()
    if field is not None: h.intra = h.intra + field
    return h.get_mean_field_hamiltonian(U=lambda r: U+0.3*side(r),
            mf="swave",nk=NKS//ncell,T=TS,tol=1e-10,fermi=0.)


@functools.lru_cache(maxsize=None)
def _attractive_state(ncell=1,inequivalent=False):
    return _attractive(ncell=ncell,inequivalent=inequivalent)


def _site_observables(h,i):
    """[n, Sx, Sy, Sz] of the electrons of site i, as matrices"""
    p = np.array(algebra.todense(operators.index(h,n=[i]).get_matrix()))
    el = _matrix(h,"electron")
    return [p@el] + [p@_matrix(h,name)@el/2. for name in ("sx","sy","sz")]


def _observe(h,ops):
    """(1/nk) sum_k sum_a f(E_a) <a|op|a> for every op, on the mesh of h"""
    hk = h.get_hk_gen()
    nk = h.nk
    out = np.zeros(len(ops))
    for k in h.geometry.get_kmesh(nk=nk):
        es,ws = np.linalg.eigh(np.array(algebra.todense(hk(k))))
        f = 0.5*(1.-np.tanh(0.5*es/TS))
        rho = (ws*f)@ws.conj().T
        out += np.array([np.trace(rho@op).real for op in ops])
    return out/nk


def _relative(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)


def test_dressed_responses_are_the_mean_field_derivatives():
    """The dressed charge and spin responses of a magnetized s-wave
    superconductor at q=0, w=0 equal the derivatives of the self-consistent
    density and magnetization, with the pairing free to respond. The
    charge needs the vertex of the pairing, and the spin needs the charge
    and the pairing. The cell has two sites with different onsite energies
    and a different U, and the field acts on one site, so the vertex of
    each site has to sit on that site. The calls pass neither U, T nor nk:
    the three are those of the loop"""
    dv = 1e-4
    h = _attractive_state(ncell=2,inequivalent=True)
    assert h.nk == NKS//2 # the mesh the response has to take
    ops = _site_observables(h,0) + _site_observables(h,1) # n, S of 0, of 1
    proj = [np.array(algebra.todense(operators.index(h,n=[i]).get_matrix()))
            for i in (0,1)]
    sig = sum([e*_matrix(h,name) for (e,name) in zip(EDIR,("sx","sy","sz"))])
    # a potential on site 0, and a Zeeman field on the spin of site 1
    fields = [proj[0]@_matrix(h,"tauz"),proj[1]@sig/2.]
    fd = []
    for f in fields:
        o = [_observe(_attractive(ncell=2,inequivalent=True,field=s*dv*f),
                ops) for s in (1.,-1.)]
        fd.append((o[0]-o[1])/(2*dv))
    dn = fd[0][[0,4]] # the charge of the two sites to the potential
    dm = np.array([fd[1][1:4],fd[1][5:8]]) # their spin to the field
    kw = dict(q=[0.],energies=[0.],delta=1e-9)
    (_,chin) = h.get_densitychi_RPA(**kw)
    (_,chis) = h.get_spinchi_full(**kw)
    c = chis[0].reshape(3,2,3,2) # (component, site, component, site)
    chim = np.array([c[:,i,:,1]@EDIR for i in (0,1)]).real
    assert abs(dn[0]) > 0.1 and abs(dn[0]-dn[1]) > 0.1 # inequivalent
    assert np.linalg.norm(dm[0]-dm[1]) > 1e-2
    assert _relative(chin[0][:,0].real,dn) < 1e-5
    assert _relative(chim,dm) < 1e-5


def test_dressed_response_at_finite_q_is_the_staggered_derivative():
    """At q=1/2 the dressed response of the one-site chain equals the
    derivative of the loop of the doubled cell in a staggered field, a
    potential or a Zeeman field along a generic direction. The same
    derivative is the staggered part of the q=0 response of the doubled
    cell, which has two sites and so tests where each site sits in the
    Nambu basis"""
    dv = 1e-4
    h2 = _attractive_state(ncell=2)
    obs = [_site_observables(h2,i) for i in (0,1)]
    stag = [a-b for (a,b) in zip(obs[0],obs[1])] # O on site 0 minus site 1
    # the staggered fields: a potential is tau_z, a Zeeman field on S is
    # sigma/2 on the whole Nambu space
    proj = [np.array(algebra.todense(operators.index(h2,n=[i]).get_matrix()))
            for i in (0,1)]
    sig = sum([e*_matrix(h2,name) for (e,name) in zip(EDIR,("sx","sy","sz"))])
    fields = [(proj[0]-proj[1])@_matrix(h2,"tauz"),(proj[0]-proj[1])@sig/2.]
    fd = []
    for f in fields:
        o = [_observe(_attractive(ncell=2,field=s*dv*f),stag) for s in (1.,-1.)]
        fd.append((o[0]-o[1])/(2*2*dv)) # half the difference of the sites
    dn,dm = fd[0][0],fd[1][1:] # charge to a potential, spin to a field
    # the one-site chain at q=1/2
    h = _attractive_state()
    kw = dict(q=[0.5],energies=[0.],nk=NKS,delta=1e-9)
    (_,chin) = h.get_densitychi_RPA(**kw)
    (_,chis) = h.get_spinchi_full(**kw)
    assert dn < -0.5 and np.linalg.norm(dm) > 1e-2
    assert abs(chin[0][0,0].real-dn) < 1e-5*abs(dn)
    assert _relative((chis[0]@EDIR).real,dm) < 1e-5
    # the doubled cell at q=0: site 0 to site 0 minus site 0 to site 1
    kw = dict(q=[0.],energies=[0.],nk=NKS//2,delta=1e-9)
    (_,chin) = h2.get_densitychi_RPA(**kw)
    (_,chis) = h2.get_spinchi_full(**kw)
    c = chis[0].reshape(3,2,3,2) # (component, site, component, site)
    assert abs((chin[0][0,0]-chin[0][0,1]).real-dn) < 1e-5*abs(dn)
    assert _relative(((c[:,0,:,0]-c[:,0,:,1])@EDIR).real,dm) < 1e-5


def test_phase_mode_and_charge_conservation():
    """The rotation of the phase of the pairing costs no energy, so its
    generator is a zero mode of the kernel 1 - chi0 V of the six channels
    at q=0, w=0, the Anderson-Bogoliubov mode, to the tolerance of the
    loop. The residual is measured on the generator and not on an
    eigenvalue. And the total charge is conserved, so the dressed charge
    response at q=0 vanishes at a finite frequency; a vertex of the charge
    alone, with the U and the temperature of the loop, gives 0.66 here.
    The same holds for the supercell of the state"""
    from pyqula.chitk import channelchi
    from pyqula.chitk.rpa import chi_ops_RPA
    h = _attractive_state()
    pAs = channelchi.channel_projectors(h)
    V = channelchi.channel_vertex(h,channelchi.recorded_interaction(h))
    (_,chi0) = chi_ops_RPA(h,pAs=pAs,pBs=pAs,q=[0.],energies=[0.],nk=NKS,
            delta=1e-12,T=TS)
    ev = _observe(h,list(pAs))/2. # <n-1>, <S>, <Px>, <Py>
    assert abs(ev[4]) > 0.1 # a superconductor
    g = np.zeros(6)
    g[4],g[5] = ev[5],-ev[4] # d(Px,Py)/dtheta = 2 (Py,-Px)
    g = g/np.linalg.norm(g)
    assert np.linalg.norm((np.identity(6)-chi0[0]@V)@g) < 1e-7
    (_,chin) = h.get_densitychi_RPA(q=[0.],energies=[0.3],nk=NKS,delta=1e-4)
    assert abs(chin[0][0,0]) < 1e-4
    # the doubled cell of the same state, with the mesh left to the
    # Hamiltonian: the conservation holds on the mesh of the loop only,
    # which in the doubled cell is half of it
    h2 = h.get_supercell(2)
    (_,chin) = h2.get_densitychi_RPA(q=[0.],energies=[0.3],delta=1e-4)
    assert np.max(np.abs(np.sum(chin[0],axis=0))) < 1e-4


NKF = 40


def _ferromagnet(field=None,nambu=False):
    """Self-consistent ferromagnetic state of the Hubbard chain with U=4
    and onsite energy 1.0, away from half filling, at the temperature TS
    and a fixed chemical potential; field is a matrix added before the
    loop"""
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_onsite(1.0)
    if nambu: h.setup_nambu_spinor()
    if field is not None: h.intra = h.intra + field
    return h.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=NKF,T=TS,
            tol=1e-11,fermi=0.,mix=0.5)


def test_normal_magnet_responses_are_the_mean_field_derivatives():
    """The dressed zz and nn of a doped ferromagnet without Nambu spinor
    equal the derivatives of the self-consistent magnetization and
    density. Away from particle-hole symmetry the bare response mixes Sz
    with the charge, so the vertex of the spin alone and the one of the
    charge alone both miss: they gave zz = -0.100 for -0.077 and
    nn = -0.154 for -0.190. The calls pass neither U nor T, the two are
    those of the loop. At finite q and frequency the same responses equal
    the ladder of the pair basis, and the same state with a Nambu spinor
    and no pairing has the same response"""
    from pyqula.chitk.pairchi import pair_chi_rpa
    dv = 1e-4
    h = _ferromagnet()
    ops = [np.identity(2),np.diag([0.5,-0.5])] # n and Sz
    fd = []
    for f in ops: # a potential, and a Zeeman field along z
        o = [_observe(_ferromagnet(field=s*dv*f),ops) for s in (1.,-1.)]
        fd.append((o[0]-o[1])/(2*dv))
    (dnn,dzn),(dnz,dzz) = fd
    assert abs(_observe(h,ops)[1]) > 0.1 and abs(dzn) > 0.05 # coupled
    kw = dict(q=[0.],energies=[0.],nk=NKF,delta=1e-9)
    chin = h.get_densitychi_RPA(**kw)[1][0][0,0].real
    chiz = h.get_spinchi_full(**kw)[1][0][2,2].real
    assert abs(chiz-dzz) < 1e-5*abs(dzz)
    assert abs(chin-dnn) < 1e-5*abs(dnn)
    # finite q and frequency, against the pair basis
    kw = dict(q=[0.2,0.,0.],energies=[0.3],nk=NKF,delta=2e-2)
    chin = h.get_densitychi_RPA(**kw)[1][0]
    chis = h.get_spinchi_full(**kw)[1][0]
    pair = dict(kw,T=TS)
    assert np.max(np.abs(chis-pair_chi_rpa(h,**pair)[1][0])) < 1e-10
    assert np.max(np.abs(chin-pair_chi_rpa(h,ops=[np.identity(2)],
            **pair)[1][0])) < 1e-10
    # the Nambu spinor without a condensate changes nothing
    hn = _ferromagnet(nambu=True)
    assert np.max(np.abs(chis-hn.get_spinchi_full(**kw)[1][0])) < 1e-8
    assert np.max(np.abs(chin-hn.get_densitychi_RPA(**kw)[1][0])) < 1e-8


def test_magnet_response_takes_the_mesh_of_its_loop():
    """The rotation of the spin of a magnet costs no energy, so its
    generator is a zero mode of the kernel 1 - chi0 V of the channels at
    q=0, w=0, measured on the generator and not on an eigenvalue. This
    holds on the k-mesh the loop was converged on and on no other one, so
    a dressed response without nk takes that mesh, and an nk that is not
    the mesh of the loop is refused. On the doped ferromagnetic chain of
    nk=40 the residual is 2e-12 on its own mesh and 4.3e-4 on nk=60, the
    default of a Hamiltonian that does not come from a loop"""
    from pyqula.chitk import channelchi
    from pyqula.chitk.rpa import chi_ops_RPA
    h = _ferromagnet()
    pAs = channelchi.channel_projectors(h)
    V = channelchi.channel_vertex(h,channelchi.recorded_interaction(h))
    S = _observe(h,list(pAs))[1:4] # the moment, (Sx, Sy, Sz)
    assert np.linalg.norm(S) > 0.1 # a magnet
    g = np.zeros(4)
    g[1:4] = np.cross(EDIR,S) # its rotation about a generic axis
    g = g/np.linalg.norm(g)
    def residual(**kw):
        (_,chi0) = chi_ops_RPA(h,pAs=pAs,pBs=pAs,q=[0.],energies=[0.],
                delta=1e-12,**kw)
        return np.linalg.norm((np.identity(4)-chi0[0]@V)@g)
    kw = channelchi.loop_kwargs(h,{}) # what the dressed responses take
    assert kw["nk"] == NKF
    assert residual(**kw) < 1e-8
    assert residual(nk=60,T=TS) > 1e-5 # another mesh
    with pytest.raises(ValueError): # so another mesh is refused
        h.get_spinchi_full(q=[0.],energies=[0.],nk=60)


def _cluster(mf,V1=0.,field=None,fermi=None):
    """Self-consistent state of an open chain of four sites, a 0D
    Hamiltonian, with U=2 and a first-neighbor V1, a ramp of onsite
    energies, a Rashba coupling and a small field in a generic direction,
    at the temperature TS. The loop holds the filling 0.3, 2.4 electrons,
    which leaves a level at the Fermi energy filled in part; with fermi
    it runs at that chemical potential instead. mf is the initial guess,
    and field a matrix added before the loop. Returns the SCF object"""
    from pyqula.scftk.spinspin import VJinteraction
    g = geometry.chain().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(lambda r: 0.2*r[0])
    h.add_rashba(0.3)
    h.add_exchange([0.05,0.02,0.1])
    if field is not None: h.intra = h.intra + field
    kw = dict(filling=0.3) if fermi is None else dict(fermi=fermi)
    scf = VJinteraction(h,U=2.0,V1=V1,mf=mf,nk=1,T=TS,tol=1e-11,mix=0.5,
            maxiter=20000,**kw)
    assert scf.converged
    return scf


def test_loop_at_fixed_filling_holds_the_number():
    """A mean-field loop that holds its filling answers a uniform field
    with the number of electrons held: its chemical potential moves. The
    dressed responses of such a state are then the derivatives of that
    loop, which at the uniform point, a 0D Hamiltonian or q=0, are not
    those at fixed chemical potential when a level sits at the Fermi
    energy. On the cluster the two differ by 0.08 of 0.23 in the spin, and
    on the chain by a factor of two. The fields are a potential and a
    Zeeman field in a generic direction on one site. The same holds on
    the pair basis, which a V1 in the loop takes. At a finite frequency
    the total charge still does not respond, where the same state from a
    loop at its chemical potential gives 0.92"""
    dv,n = 1e-4,4
    kw = dict(energies=[0.],delta=1e-9)
    for V1 in (0.,0.6): # the site route, and the pair route
        scf = _cluster("ferro",V1=V1)
        h = scf.hamiltonian
        proj = [np.array(algebra.todense(operators.index(h,n=[i]).get_matrix()))
                for i in range(n)]
        spin = [_matrix(h,name)/2. for name in ("sx","sy","sz")]
        obs = [p for p in proj] + [p@s for s in spin for p in proj] # n, S
        fields = [proj[1],proj[1]@sum([e*s for (e,s) in zip(EDIR,spin)])]
        fd = []
        for f in fields:
            o = [_observe(_cluster(scf.mf,V1=V1,field=s*dv*f).hamiltonian,
                    obs) for s in (1.,-1.)]
            fd.append((o[0]-o[1])/(2*dv))
        dn,dm = fd[0][:n],fd[1][n:] # charge to the potential, spin to the field
        chis = h.get_spinchi_full(**kw)[1][0].real
        chim = chis.reshape(3,n,3,n)[:,:,:,1]@EDIR
        assert _relative(chim.ravel(),dm) < 1e-5
        if V1!=0.: continue
        chin = h.get_densitychi_RPA(**kw)[1][0].real
        assert abs(np.sum(dn)) < 1e-8 and np.max(np.abs(dn)) > 0.1
        assert _relative(chin[:,1],dn) < 1e-5
        # the same state from a loop at its chemical potential
        hmu = _cluster(scf.mf,fermi=h.fermi).hamiltonian
        chimu = hmu.get_spinchi_full(**kw)[1][0].real
        assert _relative((chimu.reshape(3,n,3,n)[:,:,:,1]@EDIR).ravel(),
                dm) > 0.1
        kww = dict(energies=[0.01],delta=2e-2)
        total = lambda hi: np.max(np.abs(np.sum(
                hi.get_densitychi_RPA(**kww)[1][0],axis=0)))
        assert total(h) < 1e-12 and total(hmu) > 0.5
    # q=0 of a chain: the ferromagnet of the test above, at its filling
    def chain(field=None,filling=None):
        hc = geometry.chain().get_hamiltonian(has_spin=True)
        hc.add_onsite(1.0)
        if field is not None: hc.intra = hc.intra + field
        kwc = dict(fermi=0.) if filling is None else dict(filling=filling)
        return hc.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=NKF,T=TS,
                tol=1e-11,mix=0.5,**kwc)
    ops = [np.identity(2),np.diag([0.5,-0.5])] # n and Sz
    filling = _observe(chain(),ops)[0]/2.
    o = [_observe(chain(field=s*dv*ops[1],filling=filling),ops)
            for s in (1.,-1.)]
    dzz = ((o[0]-o[1])/(2*dv))[1]
    h = chain(filling=filling)
    kw = dict(energies=[0.],nk=NKF,delta=1e-9)
    chiz = h.get_spinchi_full(q=[0.],**kw)[1][0][2,2].real
    assert abs(chiz-dzz) < 1e-5*abs(dzz)
    # q != 0 is the response at fixed chemical potential, 1.95 times as
    # large; with the number held by mistake the ratio would be 1
    assert h.get_spinchi_full(q=[1./NKF],**kw)[1][0][2,2].real < 1.5*dzz


def test_superconductor_response_needs_the_sum_of_its_loop():
    """The charge of a superconductor is conserved, its dressed charge
    response at q=0 vanishes at a finite frequency, only when the pairing
    is a fixed point of the sum over the k-mesh that builds the bare
    response. A loop of integration="triangle" at a finite temperature
    fills the states with the weights of the linear simplices, so its
    pairing is not that fixed point: summed over the mesh, its phase mode
    has a gap and the charge response is 5.6e-2 at w=0.3, where the loop
    of "ed" gives 1.6e-5, of the order of delta. So the response of that
    state is refused, and the loop of "ed" started from its mean field
    conserves the charge.

    Two cases mark where the refusal ends. The triangle integration of
    the bare response after a loop of "ed" is refused too (it gives 14);
    this is a second refusal, on the keyword of the call and not on the
    record of the loop, and its only test. And a gap set by hand after a
    triangle loop that ended without a condensate is served, whether the
    loop had the Nambu spinor or not: no loop converged that pairing, it
    is an external pair field, and the charge is not conserved with any
    loop (2.1e-2 here, and 2.3e-2 after "ed")"""
    from pyqula.chitk import channelchi
    def loop(integration,mf="swave"):
        h0 = geometry.chain().get_hamiltonian(has_spin=True)
        h0.add_onsite(0.4)
        h0.setup_nambu_spinor()
        return h0,h0.get_mean_field_hamiltonian(U=U,mf=mf,nk=12,T=TS,
                tol=1e-10,fermi=0.,integration=integration)
    kw = dict(q=[0.],energies=[0.3],delta=1e-3)
    (h0,ht) = loop("triangle")
    with pytest.raises(NotImplementedError): ht.get_densitychi_RPA(**kw)
    # the same loop with the sum over the mesh, from the triangle state
    (d0,dt) = (h0.get_multicell().get_dict(),ht.get_dict())
    (_,he) = loop("ed",mf={d:dt[d]-d0[d] for d in dt})
    nn = abs(he.get_densitychi_RPA(**kw)[1][0][0,0])
    assert nn < 1e-4
    # what is refused: the triangle state summed over the mesh
    v = channelchi.recorded_interaction(ht)
    (_,chi) = channelchi.dressed_response(ht,v,"charge",nk=12,T=TS,**kw)
    assert abs(chi[0][0,0]) > 1e3*nn
    # the triangle integration of the bare response, the second refusal
    with pytest.raises(NotImplementedError):
        he.get_densitychi_RPA(integration="triangle",**kw)
    # a gap set by hand on the ferromagnet of a triangle loop is served,
    # with the Nambu spinor created after the loop or before it
    for before in (False,True):
        hn = geometry.chain().get_hamiltonian(has_spin=True)
        hn.add_onsite(1.0)
        if before: hn.setup_nambu_spinor() # the loop ends with no pairing
        hn = hn.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=NKF,T=TS,
                tol=1e-10,fermi=0.,mix=0.5,integration="triangle")
        hn.setup_nambu_spinor()
        hn.add_swave(0.1)
        assert abs(hn.get_densitychi_RPA(**kw)[1][0][0,0]) > 1e2*nn


def test_the_middle_of_a_scan_in_q_is_the_uniform_point():
    """The middle of np.arange(-0.5,0.51,0.1) is -1.1e-16 and not zero, and
    the field is uniform there. A loop at fixed filling holds the number of
    electrons, so its charge does not respond and its spin responds as at
    q=0"""
    h = geometry.chain().get_hamiltonian()
    h = h.get_mean_field_hamiltonian(U=4.,filling=0.2,mf="ferro",nk=40,
                                     T=0.1,tol=1e-9)
    q = np.arange(-0.5,0.51,0.1)[5]
    assert 0.<abs(q)<1e-12
    w = np.array([0.])
    n = h.get_densitychi_RPA(q=[q,0.,0.],energies=w)[1]
    assert np.max(np.abs(n))<1e-8
    s,s0 = [h.get_spinchi_full(q=[x,0.,0.],energies=w)[1] for x in (q,0.)]
    assert np.max(np.abs(s-s0))<1e-8<0.1<np.max(np.abs(s0))
