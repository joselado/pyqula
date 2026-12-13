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
