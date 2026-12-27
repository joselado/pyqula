"""The charge response and the plasmons of a mean field with an interaction
between sites, chitk/densitychi.py on the pair basis of chitk/pairchi.py.

The dressed response is the derivative of the mean-field loop, with the
Hartree and the Fock term of the bonds, so the oracle is the loop itself,
converged again in a small onsite potential."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import pairchi
from pyqula.bsetk.interaction import bare_interaction
from pyqula.densitymatrix import full_dm


def _densities(h):
    d = np.real(np.diag(full_dm(h,nk=h.nk,delta=h.temperature)))
    return d.reshape((len(h.geometry.r),-1)).sum(axis=1)


@pytest.mark.parametrize("spin,B,V,held",[
    (True,0.,dict(U=1.5,V1=0.4),dict(fermi=0.)), # a doped metal
    (True,0.5,dict(U=1.5,V1=0.4),dict(filling=0.4)), # a magnet, filling held
    (False,0.,dict(V1=0.8),dict(filling=0.4)), # spinless, filling held
    ])
def test_static_charge_response_is_the_derivative_of_the_loop(spin,B,V,held):
    kw = dict(V,**held,nk=8,T=0.15,tol=1e-11,maxiter=3000)
    def loop(x,mf): # with the potential x on the first site
        h = geometry.bichain().get_hamiltonian(has_spin=spin)
        h.add_onsite(0.3)
        h.add_sublattice_imbalance(0.4)
        h.add_onsite([x,0.])
        if B!=0.: h.add_zeeman([0.,0.,B])
        return h.get_mean_field_hamiltonian(mf=mf,**kw)
    h = loop(0.,"CDW")
    eps = 1e-4
    ref = (_densities(loop(eps,h))-_densities(loop(-eps,h)))/(2.*eps)
    chi = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.],delta=1e-6)[1][0]
    assert np.max(np.abs(ref)) > 0.05 # it responds
    assert np.max(np.abs(chi[:,0]-ref)) < 1e-6, (chi,ref)
    with pytest.raises(ValueError): # the response of no mean field
        h.get_densitychi_RPA(V1=0.5*V["V1"],q=[0.,0.,0.],energies=[0.])


def test_response_after_removing_the_nambu_spinor():
    """Without pairing the loop in the Nambu basis converges to the same
    normal state, so after remove_nambu the response is the same one, with
    the interaction of the loop. The interaction of a sum of the two states
    is the sum, and one changed by hand is the one that is read"""
    def loop(nambu):
        h = geometry.bichain().get_hamiltonian()
        h.add_onsite(0.3)
        h.add_sublattice_imbalance(0.4)
        if nambu: h.setup_nambu_spinor()
        h = h.get_mean_field_hamiltonian(U=1.5,V1=0.4,J1=0.3,fermi=0.,mf="CDW",
                nk=6,T=0.15,tol=1e-10)
        h.remove_nambu()
        return h
    kw = dict(q=[1./6.,0.,0.],energies=[0.,0.5],delta=0.05)
    (h,hr) = (loop(False),loop(True))
    (a,b) = [x.get_densitychi_RPA(**kw)[1] for x in (h,hr)]
    assert np.max(np.abs(a-b)) < 1e-6, (a,b)
    (W,S) = (bare_interaction(h),bare_interaction(h+hr))
    hr.V = {d:3.*np.array(m) for (d,m) in hr.V.items()}
    H = bare_interaction(hr)
    for d in W:
        assert np.max(np.abs(S[d]-2.*W[d])) < 1e-10, d
        assert np.max(np.abs(H[d]-3.*W[d])) < 1e-10, d


def test_plasmons_of_the_pair_basis():
    """With an onsite U the zeros of the ladder of the pairs are those of
    the charge and the spin of every site. With a bond too, the sharp mode
    is where the charge response has its peak. The default window is in
    units of the hopping, so the modes follow the unit of energy."""
    h = geometry.bichain().get_hamiltonian()
    h.add_onsite(0.4)
    h.add_sublattice_imbalance(0.2)
    ws = np.linspace(0.02,4.,400)
    kw = dict(qpath=[[0.2,0.,0.]],energies=ws,delta=0.01)
    mf = dict(fermi=0.,mf="CDW",nk=20,T=0.05,tol=1e-10)
    hu = h.get_mean_field_hamiltonian(U=1.5,**mf)
    (a,b) = (hu.get_plasmon_bands(**kw),pairchi.plasmon_bands_pair(hu,**kw))
    assert len(a[1]) > 0 and len(a[1])==len(b[1])
    assert np.max(np.abs(a[1]-b[1])) < 1e-6
    hv = h.get_mean_field_hamiltonian(U=1.5,V1=0.8,**mf)
    (_,w,g) = hv.get_plasmon_bands(**kw)
    chi = hv.get_densitychi_RPA(q=[-0.2,0.,0.],energies=ws,delta=0.01)[1]
    peak = ws[np.argmax(np.abs(np.trace(chi.imag,axis1=1,axis2=2)))]
    assert np.min(np.abs(w[np.abs(g)<0.3]-peak)) < 0.01, (w,peak)
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    h = h.get_mean_field_hamiltonian(V1=1.5,filling=0.5,mf="CDW",nk=20,
            tol=1e-10)
    w = [(h*s).get_plasmon_bands(qpath=[[0.25,0.,0.]])[1]/s for s in (1.,1e-3)]
    assert len(w[0]) > 0 and len(w[0])==len(w[1])
    assert np.max(np.abs(w[0]-w[1])) < 1e-6
