from itertools import product
import numpy as np

def target_moduli(v1,v2,m):
    """Given two vectors, obtain a linear combination with a certain moduli"""
    n = 2*int(m) # estimate of the number
    n = 1
    for i in range(-n,n+1):
        for j in range(-n,n+1):
            v = i*v1 + j*v2
            if abs(np.sqrt(v.dot(v))-m)<1e-3: return v
    raise ValueError("no integer combination of the two reciprocal "
      +"vectors has moduli "+str(m))

def closest_kreplica(g,v,v0):
    """Return the replica of the kpoint v closest to the kpoint v0, in
    reduced coordinates. When v is itself as close as any of its replicas,
    v is returned: from Gamma, a point of the zone boundary such as X and
    its opposite -X are at the same distance, and what is odd in k has the
    opposite sign on the way to each of them. A replica on top of v0 is not
    taken, so a path from Gamma to Gamma crosses the Brillouin zone."""
    d = g.dimensionality
    if d==0: return np.zeros(3) # for 0d
    if d not in (1,2,3):
        raise ValueError("no closest-replica rule for dimensionality "
          +str(d))
    from ..geometry import reciprocal_vectors
    B = np.array(reciprocal_vectors(g)[:d]) # reciprocal lattice vectors
    v,v0 = np.array(v),np.array(v0)
    def distance(w): # between the replica w and the reference point
        dw = (w-v0)[:d]@B
        return np.sqrt(dw.dot(dw))
    dv = distance(v) # of the given point
    vo,dmax = v,np.inf
    for n in product(range(-2,3),repeat=d): # loop over replicas
        w = v + np.array(n+(0,)*(3-d))
        dw = distance(w)
        if 1e-4<dw<dmax: vo,dmax = w,dw
    if 1e-4<dv<dmax+1e-6: return v # as close as the best replica
    return vo




def same_kpoint(k1,k2,tol=1e-6):
    """Check if two kpoints are the same"""
    dk = np.array(k1) - np.array(k2) # difference
    dk = np.abs(dk) # absolute value
    dk = np.exp(1j*dk*np.pi*2.) # to the unit circle
    if np.max(np.abs(dk-1.))>tol: return False
    else: return True






def closest_path(g,kps):
    """Given a list of kpoints, return the closest path"""
    out = [kps[0]] # first point
    for i in range(len(kps)-1): # loop over kpoints
        k = closest_kreplica(g,kps[i+1],out[i])
        out.append(k) # store
    return out



def k2path(g,kp,nk=100):
    """Given a set of kpoints, return the path"""
    kp = closest_path(g,kp) # reduced path
    kp = [np.array(k) for k in kp] # convert to arrays
    ks = [] # empty list of kpoints
    from ..geometry import reciprocal_vectors
    b1,b2,b3 = reciprocal_vectors(g)
    for i in range(len(kp)-1): # loop over pairs
      dk0 = kp[i+1] - kp[i] # difference
      dk = dk0[0]*b1 + dk0[1]*b2 # real reciprocal vector
      if g.dimensionality==3: dk = dk + dk0[2]*b3 # the third direction
      dk2 = dk.dot(dk) # moduli real vector
      nk2 = int(nk*np.sqrt(dk2/b1.dot(b1))) # in units of reciprocal vector
      if dk2>0.: nk2 = max(nk2,1) # a short segment keeps its first vertex
      steps = np.linspace(0.,1.,nk2,endpoint=False) # number of points
      for s in steps:
        ks += [kp[i] + dk0*s] # add kpoint
    ks += [kp[len(kp)-1]] # add the last one
    return ks

