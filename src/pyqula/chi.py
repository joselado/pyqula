from . import filewrite
import numpy as np
import scipy.linalg as lg
from . import parallel
from numba import jit
from numba import prange
import numba
from . import algebra
from .check import require_hermitian,require_index
from .chitk.chiAB import DEGENERATE_TOL,degenerate_tol,inverse_temperature
from .chitk.chiAB import frequencies_and_broadening
from .topologytk.green import scaled_energy
from .operators import Operator


def _refuse_nambu(h):
    """Raise NotImplementedError for a Nambu Hamiltonian. The density of a
    superconductor has a normal and an anomalous contraction, and the sums
    over single orbitals here have the normal one only"""
    if h.has_eh:
        raise NotImplementedError("the charge response between orbitals is "
                "not implemented for a Hamiltonian with the electron-hole "
                "(Nambu) degree of freedom, whose anomalous part it leaves "
                "out; chi.chiAB_q(h,q=[0.,0.,0.],mode='matrix') gives the "
                "density response between the sites of a superconductor")


def chargechi(h,i=0,j=0,es=None,delta=None,temp=None):
    """Compute the charge response function between the orbitals i and j,
    with Fermi-Dirac occupations at the temperature temp (step
    occupations for temp=0). At zero frequency it is the static response
    at fixed chemical potential, which has the term f'(e) of a state with
    itself and with the ones degenerate with it. By default there are 100
    energies es from -3 to 3, the broadening delta is 0.01 and temp is 1e-7,
    in units of the largest hopping"""
    if h.dimensionality!=0:
        raise ValueError("the charge response function is only implemented "
                "for 0d Hamiltonians")
    require_hermitian(h,"the charge response function")
    _refuse_nambu(h)
    hk = h.get_hk_gen() # get generator
    m = hk(0) # get Hamiltonian
    esh,ws = algebra.eigh(m)
    ws = np.transpose(ws)
    for name,ii in [("i",i),("j",j)]:
        require_index(ii,len(esh),"orbitals",name=name)
    es,delta = frequencies_and_broadening(h,es,delta,width=0.01)
    if temp is None: temp = scaled_energy(h,1e-7)
    out = 0*es + 0j # initialize
    return es,elementchi(ws,esh,ws,esh,es,i,j,temp,delta,out,
            degenerate_tol(h))

@jit(nopython=True,cache=True)
def occupation(e,T):
    """Fermi-Dirac occupation of a state of energy e at temperature T,
    (1 - tanh(e/2T))/2 as in chitk/static.py, and the step e<0 for T<=0"""
    if T<=0.:
        if e<0.: return 1.0
        return 0.0
    return (1. - np.tanh(e/(2.*T)))/2.


@jit(nopython=True,cache=True)
def pair_response(ea,eb,oa,ob,T,omegas,delta,static=True,
        tol=DEGENERATE_TOL):
    """(oa-ob)/(ea-eb-omega+i*delta) at every frequency, the term of the
    pair of states a and b. Two states of the same energy have the same
    occupation and give no response at a finite frequency. At omega=0 they
    give the derivative f'(e) of the occupation, the limit of
    (oa-ob)/(ea-eb), unless static is False. A finite system has no
    continuum of states around the pair, so there is no crossover of width
    delta between the two, as chitk.chiAB.lindhard_pair has on a k-mesh. Two
    energies are the same, and a frequency is zero, within tol, which is
    chitk.chiAB.degenerate_tol of the Hamiltonian"""
    if np.abs(ea-eb)<tol:
        fp = 0.
        if static: fp = -inverse_temperature(T)*oa*(1.-oa)
        return np.where(np.abs(omegas)<tol,fp + 0j,0j)
    return (oa - ob)*(1./(ea - eb - omegas + 1j*delta))


@jit(nopython=True,cache=True)
def elementchi(ws1,es1,ws2,es2,omegas,ii,jj,T,delta,out,tol=DEGENERATE_TOL):
    """Compute the response function, tol is the one of pair_response"""
    out  = out*0.0 # initialize
    n = len(ws1) # number of wavefunctions
    for i in range(n): # first loop over states
      oi = occupation(es1[i],T) # first occupation
      for j in range(n): # second loop over states
          oj = occupation(es2[j],T) # second occupation
          # the Lehmann matrix element is
          # <n|rho_ii|m><m|rho_jj|n>, i.e. conj(psi_n(ii)) psi_m(ii)
          # times conj(psi_m(jj)) psi_n(jj). This used to conjugate the
          # wrong member of each pair, which agrees only for real
          # amplitudes and otherwise breaks the gauge invariance of the
          # response. chitk/static.py's site_correlator writes it this
          # way.
          fac = np.conjugate(ws1[i][ii])*ws2[j][ii] # add the factor
          fac *= np.conjugate(ws2[j][jj])*ws1[i][jj] # add the factor
          out = out + fac*pair_response(es1[i],es2[j],oi,oj,T,omegas,delta,
                  True,tol)
    return out


@jit(nopython=True,parallel=True,cache=True)
def elementchi_row(ws1,es1,ws2,es2,omegas,ii,T,delta,static=True,
        tol=DEGENERATE_TOL):
    """Batched version of elementchi: computes
    [elementchi(ws1,es1,ws2,es2,omegas,ii,jj,T,delta,...) for jj in
    range(n)] all at once, one jj per numba thread, instead of pcall-ing
    elementchi once per jj. Returns an (n,len(omegas)) array."""
    n = ws1.shape[0]
    ne = omegas.shape[0]
    out = np.zeros((n,ne),dtype=np.complex128)
    for jj in prange(n): # loop over the second orbital index, in parallel
        row = np.zeros(ne,dtype=np.complex128)
        for i in range(n): # first loop over states
            oi = occupation(es1[i],T) # first occupation
            for j in range(n): # second loop over states
                oj = occupation(es2[j],T) # second occupation
                # see elementchi: the conjugation goes on the first
                # amplitude of each pair, not on both of one index
                fac = np.conjugate(ws1[i][ii])*ws2[j][ii] # add the factor
                fac = fac*np.conjugate(ws2[j][jj])*ws1[i][jj] # add factor
                row = row + fac*pair_response(es1[i],es2[j],oi,oj,T,omegas,
                        delta,static,tol)
        out[jj] = row
    return out






def chargechi_row(h,i=0,es=None,delta=None,temp=None,
        static=True):
    """Compute the charge response function between the orbital i and
    every orbital, one row per orbital, with Fermi-Dirac occupations at
    the temperature temp (step occupations for temp=0). At zero frequency
    it is the static response at fixed chemical potential, which has the
    term f'(e) of a state with itself and with the ones degenerate with it;
    static=False leaves this term out. By default there are 100 energies es
    from -3 to 3, the broadening delta is 1e-6 and temp is 1e-7, in units of
    the largest hopping"""
    if h.dimensionality!=0:
        raise ValueError("the charge response function is only implemented "
                "for 0d Hamiltonians")
    require_hermitian(h,"the charge response function")
    _refuse_nambu(h)
    hk = h.get_hk_gen() # get generator
    m = hk(0) # get Hamiltonian
    esh,ws = algebra.eigh(m)
    ws = np.transpose(ws)
    require_index(i,len(esh),"orbitals")
    es,delta = frequencies_and_broadening(h,es,delta,width=1e-6)
    if temp is None: temp = scaled_energy(h,1e-7)
    out = elementchi_row(ws,esh,ws,esh,es,i,temp,delta,static,
            degenerate_tol(h))
    return out






def chargechi_reciprocal(h,i=None,
        es=None,delta=None,write=None,**kwargs):
    """Return the charge susceptibility in reciprocal space: the response
    of the density of every site to the density of the site i (the
    central one when None), all the orbitals of a site summed (both spins
    of a spinful Hamiltonian), Fourier transformed along x. It is the
    dynamical response at every energy: at E=0 it has no term f'(e) of a
    state with itself, which chargechi has. By default there are 200 energies
    es from -4 to 4 and the broadening delta is 1e-3, in units of the largest
    hopping"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.dimensionality!=0:
        raise ValueError("the reciprocal-space charge susceptibility is only "
                "implemented for 0d Hamiltonians")
    if i is None: i = h.geometry.get_central(1)[0]
    # the correlators of the site i with every site; i was resolved and
    # then not passed, so this was the row of site 0 whatever i was. The
    # interpolation that followed evaluated on the points it was built
    # on, a no-op, and is gone. i is a site, and chargechi_row takes an
    # orbital, so the rows of the orbitals of site i are summed, and so
    # are the orbitals of every other site: a spinful chain used the site
    # index as an orbital one, and transformed over its 2N orbitals as if
    # they were 2N positions. The transform runs along x, so the sites are
    # put in the order of their x coordinate first (a chain whose sites
    # are already in that order is unchanged); it assumes evenly spaced
    # sites, as in a chain
    es,delta = frequencies_and_broadening(h,es,delta,span=4.,ne=200,
            width=1e-3)
    nsite = len(h.geometry.r)
    norb = h.intra.shape[0]//nsite # orbitals per site
    cs = 0.
    for o in range(norb): # the density of site i, every orbital of it
        cs = cs + chargechi_row(h,i=norb*i+o,es=es,delta=delta,
                static=False,**kwargs)
    cs = cs.reshape(nsite,norb,-1).sum(axis=1) # the density of every site
    sites = np.argsort(h.geometry.r[:,0],kind="stable")
    cs = cs[sites]
    freq = np.fft.fftfreq(len(cs[:,0])) # get the frequencies
    # perform the fourier transform
    fcs = np.array([np.fft.fft(ic) for ic in cs.T])
    if write:
      fo = open("CHIK.OUT","w")
      for i in range(len(freq)):
        for j in range(len(es)):
            fo.write(str(freq[i])+"  ")
            fo.write(str(es[j])+"  ")
            fo.write(str(np.abs(fcs[j][i]))+"\n")
      fo.close()
    return freq,es,np.abs(fcs) # |chi(q,E)|, one row per energy





def chiAB_trace(h,mode="trace",**kwargs):
    """The response chiAB of h without interactions, by default its average
    over the sites, mode="trace". mode="matrix" gives the response between
    every two sites and mode="diagonal" the one of each site to itself"""
    return chiAB(h,mode=mode,**kwargs)




# accelerated function to compute AB response
from .chitk.chiAB import chiAB_q
from .chitk.chiAB import chiAB



from .chitk.static import chargechi as static_charge_correlator
from .chitk.static import szchi as static_sz_correlator
from .chitk.static import sxchi as static_sx_correlator
from .chitk.static import sychi as static_sy_correlator

# poor-man's implementation
from .chitk.pmchi import pmchi

# spin-response functions
from .chitk.spinchi import spinchi_ladder
from .chitk.spinchi import spinchi_full
from .chitk.spinchi import get_iets_ldos
from .chitk.spinchi import get_qdos_iets
from .chitk.spinchi import magnon_bands

# density (charge) response functions
from .chitk.densitychi import densitychi_RPA
from .chitk.densitychi import plasmon_bands

# RPA kernel poles (collective modes / instabilities)
from .chitk.rpa import rpa_kernel_poles



def transverse_spinchi(h,q=None,**kwargs):
    """Spin response with the interaction's pair index kept, so a
    neighbour-shell density-density interaction is carried properly, see
    chitk.pairchi. It returns the tensor of the three spin components.

    At w>0 the response at q holds the excitations of momentum -q, as in
    chitk.chiAB.chiAB_q, so the magnon that get_magnon_bands gives at q is
    in the response at -q.

    q=None is the local response, as in chitk.chiAB.chiAB: every q of the
    k-mesh is dressed on its own, and the average over them is returned.

    As the other dressed responses, it takes the ensemble of the mean-field
    loop of h: for a loop that held its filling the number of electrons is
    held at q=0 and in a 0D Hamiltonian (fixed_number of
    chitk.pairchi.pair_chi_rpa, which a value given in the call overrides;
    in the average over q it is the one of the term q=0 alone). For a
    collinear state the transverse blocks do not change, since a transverse
    field does not move the charge, and the zz block changes as the one of
    get_spinchi_full (by 3.7e-2 at q=0 of a doped ferromagnetic chain)"""
    from .chitk.pairchi import pair_chi_rpa
    from .chitk import channelchi
    given = kwargs.pop("fixed_number",None) # a value given in the call
    held = channelchi.holds_number(h) if given is None else given
    def get(q): # the number is held at q=0 only
        fixed = held and channelchi.is_uniform(h,q)
        return pair_chi_rpa(h,q=q,fixed_number=fixed,**kwargs)
    if q is not None:
        if given is None: return get(q)
        return pair_chi_rpa(h,q=q,fixed_number=given,**kwargs)
    nk = channelchi.loop_nk(h,kwargs.get("nk",None),20) # as pair_chi_rpa
    kwargs["nk"] = nk
    if kwargs.get("eigen",None) is None:
        # one diagonalization of the mesh for every q, all of them on it
        from . import gpu
        from .chitk.gridchi import cache_fits
        if cache_fits(h,nk) and not gpu.get_gpu():
            from .chitk.simplexchi import MeshEigen
            kwargs["eigen"] = MeshEigen(h,nk)
    outs = [get(qi) for qi in h.geometry.get_kmesh(nk=nk)]
    return outs[0][0],np.mean([o[1] for o in outs],axis=0)


def pair_magnon_bands(h,**kwargs):
    """Magnon bands from the pair-basis ladder, see chitk.pairchi"""
    from .chitk.pairchi import magnon_bands_pair
    return magnon_bands_pair(h,**kwargs)
