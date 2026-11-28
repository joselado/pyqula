import numpy as np
from scipy.sparse import coo_matrix,csc_matrix,issparse


def add_inplane_bfield(h,**kwargs):   add_bfield(h,mode="inplane",**kwargs)
def add_offplane_bfield(h,**kwargs):   add_bfield(h,mode="offplane",**kwargs)

def add_peierls(h,mag_field,**kwargs):
    add_offplane_bfield(h,b=mag_field*2,**kwargs)





def add_bfield(h,b=0.0,phi=0.0,mode="inplane",gauge="Landau"):
    """Add an in-plane magnetic field"""
    if h.dimensionality>2:
      raise NotImplementedError("an in-plane magnetic field is only "
              "implemented for Hamiltonians up to 2d")
    # number of orbitals per site: this used to assume 2 for a spinful
    # Hamiltonian, which is wrong for a Nambu one (4 per site) and indexed
    # off the end of the position list
    nsites = len(h.geometry.r) # number of sites
    ndim = h.intra.shape[0] # dimension of the Hamiltonian
    if ndim%nsites!=0:
        raise ValueError("the Hamiltonian dimension "+str(ndim)+" is not a "
          +"multiple of the number of sites "+str(nsites))
    nper = ndim//nsites # orbitals per site
    if h.has_eh: # Nambu Hamiltonian
        # the hole block is -H*(-A), so it must pick up the conjugate
        # Peierls phase; the anomalous block has no single well defined
        # one (a Cooper pair carries charge 2e, and a field there means
        # vortices), so refuse rather than guess
        if not h.get_anomalous_hamiltonian().is_zero():
            raise NotImplementedError("an orbital magnetic field cannot be "
              +"added to a Hamiltonian that already carries a pairing "
              +"amplitude: the anomalous term has no single Peierls phase "
              +"(a Cooper pair has charge 2e, and an orbital field in a "
              +"superconductor means vortices). Add the field to the "
              +"normal-state Hamiltonian first, then turn_nambu()/"
              +"add_swave(), so that the hole block is built from the "
              +"field-carrying electron block")
        # +1 on the electron orbitals of a site, -1 on the hole ones
        ehsign = lambda i: np.where((i%nper)<nper//2,1.0,-1.0)
    else:
        ehsign = lambda i: np.ones(len(i)) # no electron-hole degree of freedom
    if not h.is_multicell: 
        h.turn_multicell() # turn to multicell form
    cphi = np.cos(phi*np.pi)
    sphi = np.sin(phi*np.pi)
    g = h.geometry # get geometry
    r = g.r # get positions
    def get_phase(r,dr): # r and dr have one row per bond
        if mode=="inplane": return 2*r[:,2]*(dr[:,0]*sphi - dr[:,1]*cphi)
        elif mode=="offplane":
            if gauge=="Landau": return r[:,1]*dr[:,0]/2.
            elif gauge=="symmetric":
                return r[:,1]*dr[:,0]/4.- r[:,0]*dr[:,1]/4.
            else: raise ValueError("unknown gauge '"+str(gauge)
                    +"', expected 'Landau' or 'symmetric'")
        else: raise ValueError("unknown mode '"+str(mode)
                +"', expected 'inplane' or 'offplane'")
    def add_phase(m,r1,r2): # add the phase
        mo = coo_matrix(m) # convert to coo matrix
        si,sj = mo.row//nper,mo.col//nper # the site of each orbital
        r = (r1[si] + r2[sj])/2. # center of each bond
        dr = r1[si] - r2[sj] # vector of each bond
        p = get_phase(r,dr)
        # the hole block carries the opposite charge, hence the
        # conjugate phase; ehsign is 1 everywhere without Nambu
        data = (mo.data+0.0j)*np.exp(1j*ehsign(mo.row)*b*p*2.*np.pi)
        out = csc_matrix((data,(mo.row,mo.col)),shape=mo.shape)
        # keep the storage of the input: a sparse Hamiltonian stays sparse
        if issparse(m): return out
        elif isinstance(m,np.matrix): return out.todense()
        else: return out.toarray()
    # now add the phase to the Hamiltonian
    h.intra = add_phase(h.intra,r,r) # add the phase
    for i in range(len(h.hopping)):
        t = h.hopping[i]
        h.hopping[i].m = add_phase(t.m,r,g.replicas(d=t.dir))
    return h




