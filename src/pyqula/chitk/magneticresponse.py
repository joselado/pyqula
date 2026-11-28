import numpy as np
from .. import algebra
from ..temperaturetk.defaults import fermi_surface_temperature

def rkky(h,R=[0,0,0],ii=0,jj=0,**kwargs):
    get = rkky_generator(h,**kwargs) # get generator
    return get(R,ii,jj) # evaluate once


def rkky_generator(h,T=None,nk=100,delta=None):
    """Return a function get(R,ii,jj) that gives the RKKY coupling between
    site ii of the cell at the origin and site jj of the cell at R, for the
    electrons of h at temperature T on an nk mesh.

    The coupling is J_ij(R) = -chi_ij(R), with chi the static spin response
    of one spin species,

      chi_ij(R) = (1/N_k^2) sum_{a,b} e^{i(k_a-k_b).R} psi_a(i) psi_a*(j)
                  psi_b(j) psi_b*(i) (f_a-f_b)/(e_a-e_b),

    so that H = -J S_i.S_j and a positive J is ferromagnetic. The double sum
    is taken as a Matsubara sum, chi = T sum_n G_ij(R,iw_n) G_ji(-R,iw_n),
    which costs N_states per frequency instead of N_states^2, and gives a
    pair of degenerate states its exact weight f'(e). The sum runs up to
    |w_n| about 40 times the largest |e|, and its tail is summed in closed
    form from the first three moments of G, which leaves an error below
    1e-6 of the coupling.

    - T: the temperature of the electrons, by default
      temperaturetk.defaults.FERMI_SURFACE_T (0.05). It sets the decay
      length of the coupling, about v_F/(pi T), and the mesh converges once
      nk is a few times v_F/T (nk of order 200 in a chain at T=0.05).
    - nk: number of k-points per direction. G(R) is periodic in R with
      period nk, so R must stay well below nk.
    """
    if delta is not None:
        raise TypeError("the RKKY coupling takes the temperature T, not "
                "delta: delta was a smearing tied to the mesh, with T=delta/2 "
                "and delta=1/nk by default, which never converged in nk; "
                "pass T (delta=d is T=d/2)")
    T = float(fermi_surface_temperature(T))
    if not T>0.:
        raise ValueError("the RKKY coupling needs a temperature T>0, got "
                +str(T))
    h = h.copy()
    h.remove_spin() # remove spin degree of freedom
    es,ws,ks = h.get_eigenvectors(kpoints=True,nk=nk) # get eigenvectors
    es = np.array(es,dtype=np.float64)
    ws = np.array(ws)
    ks = np.array(ks) # one kpoint per eigenstate
    nkt = len(es)/len(h.geometry.r) # number of kpoints of the mesh
    dim = h.geometry.dimensionality # number of periodic directions
    # Matsubara frequencies, both signs, up to 40 times the bandwidth
    emax = np.max(np.abs(es)) + 1.
    nw = int(np.ceil(40.*emax/(2.*np.pi*T))) + 1
    wn = (2.*np.arange(-nw,nw) + 1.)*np.pi*T
    z = 1j*wn
    # closed-form sums over all the frequencies: T sum 1/z^2 = -1/(4T),
    # T sum 1/z^3 = 0 and T sum 1/z^4 = 1/(48 T^3)
    s2,s4 = -1./(4.*T),1./(48.*T**3)
    ns,nz = len(es),len(z)
    if ns*nz*16 < 2**28: # 256 MB, keep the resolvent of every state
        res = 1./(z[None,:] - es[:,None])
    else: res = None # built a block of frequencies at a time
    cache = [None,None] # last R and its Bloch phases
    def get_phis(R):
        """Bloch phases of every eigenstate for this R. They do not
        depend on the sites, and rkky_map asks for a whole block of
        site pairs at the same R, so the last one is kept"""
        if cache[0] is not None and np.array_equal(cache[0],R):
            return cache[1] # the phases for this R are already there
        # same convention as geometry.bloch_phase (only the periodic
        # components enter), evaluated on every kpoint at once
        phis = np.exp(1j*2.*np.pi*(ks[:,0:dim]@R[0:dim])) # phases
        cache[0],cache[1] = R,phis # store for the next site pair
        return phis
    def green(c):
        """(1/N_k) sum_s c_s/(z - e_s) at every Matsubara frequency"""
        if res is not None: return (c@res)/nkt
        out = np.zeros(nz,dtype=np.complex128)
        nb = max(1,2**24//max(ns,1)) # frequencies per block
        for i0 in range(0,nz,nb):
            out[i0:i0+nb] = (c@(1./(z[None,i0:i0+nb] - es[:,None])))/nkt
        return out
    def get(R,ii,jj):
        R = np.array(R) # convert to array
        phis = get_phis(R) # phase, computed once per R
        a = phis*ws[:,ii]*np.conjugate(ws[:,jj]) # G_ij(R)
        b = np.conjugate(phis)*ws[:,jj]*np.conjugate(ws[:,ii]) # G_ji(-R)
        ga,gb = green(a),green(b)
        # moments of G, G = m1/z + m2/z^2 + m3/z^3 + ...
        ma = [np.sum(a*es**p)/nkt for p in range(3)]
        mb = [np.sum(b*es**p)/nkt for p in range(3)]
        t2 = ma[0]*mb[0] # coefficients of the tail of G_ij G_ji
        t3 = ma[0]*mb[1] + ma[1]*mb[0]
        t4 = ma[0]*mb[2] + ma[1]*mb[1] + ma[2]*mb[0]
        tail = t2/z**2 + t3/z**3 + t4/z**4
        chi = T*np.sum(ga*gb - tail) + t2*s2 + t4*s4
        return -chi.real # J = -chi, positive is ferromagnetic
    return get



def rkky_pm(h,nk=20,delta=1e-1,**kwargs):
    """Compute the RKKY using a poor man convolution of the k-DOS"""
    raise NotImplementedError("rkky_pm is not implemented; use rkky with "
            "mode='LR' instead")
    if h.dimensionality!=2:
        raise ValueError("rkky_pm is only for 2d Hamiltonians")
    qs0 = h.geometry.get_kmesh(nk=nk)
    qs = np.array([fR(q) for q in qs0]) # convert
    from ..fermisurface import fermi_surface_generator
    energies = [0.0] # above and below Fermi
    es,ks,ds = fermi_surface_generator(h,reciprocal=False,verbose=info,
            energies=energies,delta=delta,
            nk=nk,**kwargs)
    # we now have the energies, k-points and DOS, lets do a convolution
    d = poor_man_qpi_single_energy(ks,ds[:,i],qs) # parallel function
    out = parallel.pcall(fp,range(len(es))) # compute in parallel



