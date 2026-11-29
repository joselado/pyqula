import numpy as np

def get_local_energy(CS):
    """Return the local energy at each site for the current snapshot.

    A bond (i,j) between two different sites is shared, half of it to each
    site, so that the local energies add up to the total energy. A pair
    (i,i), a site coupled to its own periodic images, belongs to site i
    alone and is counted fully, as in the Ising and lattice-gas models.
    The sign convention is the one of the total energy
    (classicalspin.energy_jax_master): +m_i.b_i and +m_i.J_ij.m_j"""
    mx,my,mz = CS.get_magnetization()
    ms = np.array([mx,my,mz]).T # (nsites,3) unit vectors
    out = np.sum(ms*np.array(CS.b),axis=1) # Zeeman energy of each site
    # as many pairs as exchange tensors, as the energy reads them
    npairs = min(len(CS.pairs),len(CS.j))
    if npairs==0: return out # no exchange at all
    pairs = np.array(CS.pairs)[:npairs]
    js = np.array(CS.j)[:npairs]
    p0,p1 = pairs[:,0],pairs[:,1]
    ep = np.einsum("pa,pab,pb->p",ms[p0],js,ms[p1]) # energy of each pair
    same = p0==p1 # a site with its own periodic images
    np.add.at(out,p0,np.where(same,1.0,0.5)*ep) # all, or half of a bond
    np.add.at(out,p1[~same],0.5*ep[~same]) # the other half of a bond
    return out
