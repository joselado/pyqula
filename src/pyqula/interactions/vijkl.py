import numpy as np

def Vijkl(h,n=4,fv=None):
    """Return the Coulomb matrix elements between the n eigenstates of a 0d
    Hamiltonian closest to zero energy (see get_vijkl), for the interaction
    fv(r), or 1/r between different sites when fv is None"""
    numw = n
    if h.dimensionality!=0: # only for 0D
        raise ValueError("the Coulomb matrix elements are only implemented "
                "for 0d Hamiltonians")
    if h.has_eh:
        raise NotImplementedError("the Coulomb matrix elements are not "
                "implemented for Hamiltonians with the electron-hole (Nambu) "
                "degree of freedom")
    es,ws = h.get_eigenvectors(numw=numw) # get eigenstates
    g = h.geometry # geometry
    r = np.array(g.r,dtype=np.float64)
    if fv is None: # Coulomb, zero for the same site
        dr = r[None,:,:] - r[:,None,:] # dr[a,b] = r_b - r_a
        r2 = np.sum(dr*dr,axis=2)
        far = r2>=0.1
        vs = np.zeros(r2.shape)
        vs[far] = 1./np.sqrt(r2[far])
    else: vs = np.array([[fv(r1-r2) for r1 in r] for r2 in r]) # interaction
    return get_vijkl(np.array(ws),vs)


def get_vijkl(ws,vs):
    """Return the Vijkl elements, given a distance interaction vs,

    V_ijkl = sum_ab vs[a,b] rho_ij(a) rho_kl(b)

    with a, b the sites and rho_ij(a) = sum_s conj(w_i[a,s]) w_j[a,s] the
    pair density on a site, summed over its components, the spin of a
    spinful Hamiltonian. It is V = rho vs rho^T, two matrix products."""
    n,nc = ws.shape # number of wavefunctions and of components
    rho = np.conjugate(ws)[:,None,:]*ws[None,:,:]
    rho = rho.reshape(n*n,len(vs),nc//len(vs)).sum(axis=2) # on every site
    out = (rho@vs)@rho.T
    return np.array(out.reshape(n,n,n,n),dtype=np.complex128)
