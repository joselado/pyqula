"""The static response of a Nambu (Bogoliubov-de Gennes) Hamiltonian
against the finite difference of the expectation value it describes.

The oracle is the expectation value of the electron part of the operator,
summed with f(E) over every BdG state of the same k-mesh in plain numpy and
differentiated in the field that couples to it, at fixed pairing. The
static q=0 response must equal that derivative, which stays finite for the
charge of a gapped superconductor and goes to the Yosida value for the
spin."""
import numpy as np
from pyqula import geometry, algebra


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


def test_dressed_spin_response_is_the_mean_field_derivative():
    """The RPA dressing takes the bare response of a Nambu Hamiltonian with
    its factor 1/2: with a repulsive U=0.8 on the superconducting chain the
    dressed chi_zz(q=0,w=0) equals the derivative of the magnetization of
    the self-consistent mean field in a Zeeman field. The first order
    change of the singlet pairing vanishes by symmetry, so the spin vertex
    alone is exact here"""
    T,db = 0.1,1e-4
    def mf(bz):
        return _superconducting_chain(bz=bz).get_mean_field_hamiltonian(
                U=0.8,mf="ferro",nk=NK,T=T,tol=1e-12)
    h = mf(0.)
    sz = _matrix(h,"sz")@_matrix(h,"electron")/2.
    mv = [_expectation(mf(s*db),sz,T) for s in (1.,-1.)]
    dmdb = (mv[0]-mv[1])/(2*2*db)
    (_,chi) = h.get_spinchi_full(q=[0.],energies=[0.],nk=NK,delta=1e-9)
    (_,chi0) = h.get_spinchi_full(RPA=False,q=[0.],energies=[0.],nk=NK,
            delta=1e-9,T=T)
    assert abs(chi0[0][2,2].real-dmdb) > 1e-2*abs(dmdb) # U matters
    assert abs(chi[0][2,2].real-dmdb) < 1e-5*abs(dmdb)
