import numpy as np
from . import extract

def delta2dvector(uu,dd,ud):
    """Transform Deltas to dvectors"""
    out = [(dd + uu)/2.,-1j*(dd-uu)/2,ud] # compute the d-vector
    return np.array(out) # return dvectors (three matrices)


def dvector2delta(ds):
    """Transform a certain dvector into deltauu, deltadd and deltaud"""
    ds = np.array(ds)
    delta = [0.,0.,0.]
    delta[0] = ds[0]-1j*ds[1] # up up
    delta[1] = ds[0]+1j*ds[1] # down down
    delta[2] = ds[2] # up down
    return np.array(delta) # return the delta

dvector2deltas = dvector2delta

def dvector2deltas_old(ds):
    """Transform a certain dvector into deltauu, deltadd and deltaud"""
    raise NotImplementedError("dvector2deltas_old is superseded and probably "
            "has a wrong sign; use dvector2deltas instead")
    # this function has probably a missing sign somewhere
    deltas = [0.,0.,0.]
    deltas[0] = ds[0]+ds[1]
    deltas[1] = -1j*(ds[0]-ds[1]) # this sign might not be ok
    deltas[2] = ds[2]
    return np.array(deltas)


def check_spinful_nambu(h):
    """Raise unless h has the electron-hole degree of freedom (a Nambu
    Hamiltonian is always spinful). Everything below reads the pairing out
    of a 4x4 spin x electron-hole block per site
    (extract.extract_triplet_pairing), so on a normal Hamiltonian it
    silently returned an array of zeros of the wrong length."""
    if not h.check_mode("spinful_nambu"):
        raise ValueError("the d-vector needs a spinful Nambu Hamiltonian "
          +"(has_spin and has_eh); this one has has_spin="+str(h.has_spin)
          +" and has_eh="+str(h.has_eh)+". Call setup_nambu_spinor() on a "
          +"spinful Hamiltonian first")


def extract_dvector_from_hamiltonian(h):
    """Return a function that computes the d-vector matrix at a k-point"""
    check_spinful_nambu(h) # the extraction assumes this Hilbert space
    hk = h.get_hk_gen() # get Bloch Hamiltonian generator
    def f(k): # define function
        m = hk(k) # compute Bloch Hamiltonian
        (uu,dd,ud) = extract.extract_triplet_pairing(m) # pairing matrices
        return delta2dvector(uu,dd,ud) # return d-vector
    return f # return function

def matrix2dvector(m,m_minus=None):
    """Return the dvectors from a matrix. For the hopping matrix of a
    lattice vector R, m_minus is the one of -R"""
    (uu,dd,ud) = extract.extract_triplet_pairing(m,m_minus) # matrices
    return delta2dvector(uu,dd,ud) # return d-vector


def bond_dvectors(h):
    """The d-vector matrices of h in real space, a dictionary with one array
    (3,n,n) for each lattice vector. d(k) is their Fourier sum, so the mean
    over the Brillouin zone of a product of two d(k) is the sum over the
    lattice vectors of the same product, with no k-mesh"""
    check_spinful_nambu(h) # the extraction assumes this Hilbert space
    dd = h.get_multihopping().get_dict()
    zero = np.zeros(h.intra.shape)
    return {tuple(int(x) for x in d):
                matrix2dvector(m,dd.get(tuple(-x for x in d),zero))
            for (d,m) in dd.items()}


def dvector2nonunitarity(m):
    """Given a matrix of d-vectors, compute the non-unitarity vector

    The convention is q = i*(d x d^*), fixed by

        Delta Delta^dag = |d|^2 * identity + q.sigma

    with Delta = i*(d.sigma)*sigma_y. The state is unitary iff q = 0, and
    q is the spin moment of the Cooper pairs: a pure up-up pairing
    (d proportional to (1,i,0)) gives q along +z. Note this is the
    opposite order of the cross product to i*(d^* x d), which returns -q.
    """
    out = 1j*np.cross(m,np.conjugate(m),axis=0) # q = i*(d x d^*)
    return out.real # it is real by construction


def mean_square_nonunitarity(ds):
    """The mean over the Brillouin zone of |Q_ij(k)|^2, as an array (3,n,n)
    for the x, y and z components of the non-unitarity matrix

        Q_ij(k) = i sum_l d_il(k) x d_jl(k)^*,

    the spin part of Delta(k) Delta(k)^dagger for the d-vectors ds of the
    bonds (bond_dvectors). The mean of its diagonal is the q of
    dvector_non_unitarity. The sum over the pairing partners l makes it the
    same for every unit cell of one Hamiltonian. |Q_ij(k)|^2 has harmonics up
    to four times the range of the pairing, so 4*range+1 points along each
    direction give the exact mean"""
    Rs = [R for R in ds if np.any(ds[R])] # the paired cells
    out = np.zeros(ds[(0,0,0)].shape)
    if len(Rs)==0: return out # no triplet pairing
    nks = 4*np.max(np.abs(Rs),axis=0) + 1
    for n in np.ndindex(*nks):
        phases = np.exp(2j*np.pi*np.array(Rs)@(np.array(n)/nks))
        d = sum(p*ds[R] for (p,R) in zip(phases,Rs)) # d(k)
        dc = np.conjugate(np.transpose(d,(0,2,1)))
        Q = [d[a]@dc[b] - d[b]@dc[a] for (a,b) in ((1,2),(2,0),(0,1))]
        out += np.abs(Q)**2
    return out/np.prod(nks)


def average_hamiltonian_dvector(h,nk=None,
    spatial_sum=True,
    non_unitarity=False
    ):
    """Compute the average d-vector of a Hamiltonian, as the three
    k-averaged squared components (|dx|^2,|dy|^2,|dz|^2). Each is summed
    over the pairing partners of a site, and the average is computed from
    the real-space bonds, so it is exact. Optional arguments
       - nk has no effect
       - spatial_sum = True, return the mean over the sites, and with False
         one column for each site
       - non_unitarity = False, average the squared components of the
         non-unitarity matrix Q = i*(d x d^dagger) instead of those of d
         (mean_square_nonunitarity). This is a magnitude only, and unlike
         get_dvector_non_unitarity it carries no sign, so use it to ask
         whether the state is non-unitary rather than in which direction.
    """
    ds = bond_dvectors(h)
    if non_unitarity: out = mean_square_nonunitarity(ds)
    else: out = np.sum([np.abs(d)**2 for d in ds.values()],axis=0)
    out = np.sum(out,axis=1) # sum over rows
    if spatial_sum: out = np.mean(out,axis=1) # sum over columns
    return out # return a vector

def dvector_times_rij_map(h,nrep=4):
    """Compute the dvector times rij"""
    check_spinful_nambu(h) # the extraction assumes this Hilbert space
    from ..geometry import positions_on_crystal
    g = h.geometry
    h = h.supercell(nrep) # create a supercell (if needed)
    hi = h.get_hopping_dict()[(0,0,0)]
    dms = matrix2dvector(hi) # get the dvectors
    rs = positions_on_crystal(g,h.geometry) # the sites of the cells of g
    ds = np.zeros(rs.shape,dtype=np.complex128) # array with the result
    for i in range(len(rs)):
        for j in range(len(rs)):
            d = np.cross(dms[:,i,j],rs[i]-rs[j])
            ds[i,:] = ds[i,:] + d # add contribution
    m = np.array([rs[:,0],rs[:,1],rs[:,2],ds[:,0],ds[:,1],ds[:,2]]).T.real
    m = np.round(m,5) # round values
    np.savetxt("DxR_MAP.OUT",m) # write in the file


def dvector_non_unitarity_map(h,nrep=2,**kwargs):
    """Write a real-space map of the d-vector non-unitarity to
    NON_UNITARITY_MAP.OUT, with columns (x,y,z,qx,qy,qz). Optional arguments
       - nrep = 2, number of replicas written for each direction
       - nk has no effect, see dvector_non_unitarity
    See get_dvector_non_unitarity for the definition of q."""
    ds = dvector_non_unitarity(h,**kwargs) # dvectors
    from ..geometry import replicate_array,map_supercell
    rs = map_supercell(h.geometry,nrep).r # the sites of the cells of h
    ds = replicate_array(h.geometry,ds,nrep=nrep) # replicate
    m = np.array([rs[:,0],rs[:,1],rs[:,2],ds[:,0],ds[:,1],ds[:,2]]).T
    np.savetxt("NON_UNITARITY_MAP.OUT",m) # write in the file


def dvector_non_unitarity(h,nk=None):
    """Compute the non-unitarity vector of the spin-triplet d-vector,
    resolved per site, as an array of shape (number of sites, 3).

    For a spin-triplet pairing matrix Delta = i*(d.sigma)*sigma_y one has

        Delta Delta^dag = |d|^2 * identity + q.sigma,  q = i*(d x d^*)

    so the state is unitary (Delta Delta^dag proportional to the identity)
    iff q = 0. When it is non-zero, q is real and is the spin moment of the
    Cooper pairs: it is parallel to the magnetization in a ferromagnetic
    spin-triplet superconductor, and it points along +z for a pure up-up
    pairing. It is averaged over the Brillouin zone and summed over the
    pairing partners of each site. That average is the sum of
    i*(d x d^*) over the bonds of each site, and it is computed as this
    sum, so it is exact and nk has no effect.

    With a spin-singlet pairing on the same bonds, Delta Delta^dag also
    carries the singlet-triplet interference 2*Re(psi^* d).sigma, which q
    leaves out: it can move spin between the sites of a cell, but summed
    over the cell it vanishes, so it carries no net spin."""
    out = np.sum([dvector2nonunitarity(d)
                  for d in bond_dvectors(h).values()],axis=0)
    ds = np.sum(out,axis=1).T # sum over rows
    return ds

