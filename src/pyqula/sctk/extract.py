from .. import filewrite
import numpy as np
from ..multihopping import MultiHopping
from .. import algebra
from ..check import require_nambu

# superconductivity.py imports several names from this module, so importing
# get_eh_sector/build_nambu_matrix at the top level here would make the two
# modules unimportable depending on which one is reached first; they are
# imported inside the two functions that use them instead

def extract_anomalous_dict(dd):
    """Given a dictionary, extract the anomalous part"""
    from ..superconductivity import get_eh_sector,build_nambu_matrix
    out = dict()
    for key in dd:
        d = dd[key] # get this patrix
        m01 = get_eh_sector(d,i=0,j=1)
        m10 = get_eh_sector(d,i=1,j=0)
        m = build_nambu_matrix(m01*0.0,c12=m01,c21=m10) # build matrix
        out[key] = m
    return out # return dictionary


def extract_normal_dict(dd):
    """Given a dictionary, extract the anomalous part"""
    from ..superconductivity import get_eh_sector,build_nambu_matrix
    out = dict()
    for key in dd:
        d = dd[key] # get this patrix
        m00 = get_eh_sector(d,i=0,j=0)
        m = build_nambu_matrix(m00) # build matrix
        out[key] = m
    return out # return dictionary




def get_anomalous_hamiltonian(self):
    """Return the anomalous part of a Hamiltonian, its electron-hole blocks
    with the electron-electron and hole-hole ones set to zero. The blocks
    are read from the matrices: the hole block of a slice at fixed
    transverse momentum k comes from the electron block at -k, so it
    cannot be rebuilt from the electron block of the slice itself."""
    require_nambu(self,"the anomalous part")
    h = self.copy()
    dd = extract_anomalous_dict(self.get_multihopping().get_dict())
    h.set_multihopping(MultiHopping(dd))
    return h


def get_singlet_hamiltonian(self):
    """Return only the anomalous spin singlet superconducting state"""
    self = self.copy()
    dd = self.get_multihopping().get_dict() # return the dictionary
    dd = extract_singlet_dict(dd)
    self.set_multihopping(MultiHopping(dd))
    return self


def get_triplet_hamiltonian(self):
    """Return only the anomalous spin singlet superconducting state"""
    h = get_anomalous_hamiltonian(self)
    return h - get_singlet_hamiltonian(h)



def extract_pairing(m):
  """Extract the pairing from a matrix, assuming it has the Nambu form"""
  # the four spin x electron-hole components of a site are consecutive, so
  # every pairing block is a constant-stride slice, ud[i,j] = m[4*i,4*j+2]
  m = algebra.todense(m) # dense matrix
  ud = np.array(m[0::4,2::4],dtype=np.complex128)
  dd = np.array(m[1::4,2::4],dtype=np.complex128)
  uu = np.array(m[0::4,3::4],dtype=np.complex128)
  return (uu,dd,ud) # return the three matrices



def extract_triplet_pairing(m,m_minus=None):
  """Extract the pairing from a matrix, assuming it has the Nambu form. For
  the hopping matrix of a lattice vector R, m_minus is the one of -R"""
  m = algebra.todense(m) # dense matrix
  if m_minus is None: m_minus = m # a Bloch or an onsite matrix
  m_minus = algebra.todense(m_minus)
  # strided slices, the transpose implements the (4*j+3,4*i+1) index swap
  ud = (np.array(m[0::4,2::4])
          - np.conjugate(np.array(m_minus[3::4,1::4]).T))/2.
  dd = np.array(m[1::4,2::4],dtype=np.complex128)
  uu = np.array(m[0::4,3::4],dtype=np.complex128)
  return (uu,dd,ud) # return the three matrices


def zone_mean_square(h):
    """The diagonal of the mean of H(k)@H(k) over the Brillouin zone. H(k) is
    the Fourier sum of the hoppings H_R, so the mean is the sum over R of
    H_R@H_-R: it is exact and needs no k-mesh"""
    dd = h.get_multihopping().get_dict()
    out = np.zeros(h.intra.shape[0],dtype=np.complex128)
    for d in dd:
        minus = tuple(-x for x in d)
        if minus not in dd: continue # a zero hopping
        out += np.sum(np.asarray(algebra.todense(dd[d]))
                *np.asarray(algebra.todense(dd[minus])).T,axis=1)
    return out


def extract_singlet_dict(dd):
    """Given a dictionary, extract the anomalous singlet part"""
    out = dict()
    for key in dd:
        d = dd[key] # get this matrix
        m = np.zeros(d.shape,dtype=np.complex128) # initialize
        key2 = (-key[0],-key[1],-key[2]) 
        m0 = algebra.todense(dd[key]) # dense matrix
        m1 = algebra.todense(dd[key2]) # dense matrix
        # the four blocks are strided slices, and the index swap between the
        # two matrices of a pair is a transpose
        m[0::4,2::4] = (np.array(m0[0::4,2::4])
                       +np.conjugate(np.array(m1[3::4,1::4]).T))/2.
        m[3::4,1::4] = (np.array(m0[3::4,1::4])
                       +np.conjugate(np.array(m1[0::4,2::4]).T))/2.
        m[2::4,0::4] = (np.array(m0[2::4,0::4])
                       +np.conjugate(np.array(m1[1::4,3::4]).T))/2.
        m[1::4,3::4] = (np.array(m0[1::4,3::4])
                       +np.conjugate(np.array(m1[2::4,0::4]).T))/2.
        out[key] = m
    return out # return dictionary


def extract_triplet_dict(dd):
    dd = extract_anomalous_dict(dd) # anomalous part
    ds = extract_singlet_dict(dd) # singlet part
    from ..multihopping import MultiHopping
    return (MultiHopping(dd) - MultiHopping(ds)).get_dict()



def extract_singlet_pairing(m):
  """Extract the pairing from a matrix, assuming it has the Nambu form"""
  m = algebra.todense(m) # dense matrix
  # strided slices, the transpose implements the (4*j+3,4*i+1) index swap
  ud = (np.array(m[0::4,2::4]) + np.conjugate(np.array(m[3::4,1::4]).T))/2.
  return ud




def extract_singlet_hamiltonian(h):
    """Given a Hamiltonian, return only the superconducting singlet term"""
    h = h.copy() # copy Hamiltonian
    dd = h.get_dict() # extract dictionary
    dd = extract_singlet_dict(dd) # extract the singlet
    from ..multicell import set_dictionary
    h = set_dictionary(h,dd) # set the dictionary
    return h # return the singlet Hamiltonian


def extract_triplet_hamiltonian(h):
    """Given a Hamiltonian, return only the superconducting triplet term"""
    h = get_anomalous_hamiltonian(h)
    return h - extract_singlet_hamiltonian(h) # return the triplet



def extract_custom_pairing(m,mode="all"):
    """Given a matrix, extract the pairing matrix according to some rule"""
    raise NotImplementedError("extract_custom_pairing is not implemented; use "
            "extract_absolute_pairing or extract_pairing_kmap instead")
    if mode=="singlet": # singlet, with sign
        m = extract_singlet_pairing(m) # matrix with pairings 
        return m
    elif mode=="triplet": # triplet, summed over
        ms = extract_triplet_pairing(m) # matrix with pairings 
        m = np.sum(np.abs(np.array(ms))**2,axis=0)
        return m
    elif mode=="all": # compute all in absolute value
        ms = extract_triplet_pairing(m) # matrix with pairings (3 of them)
        mt = np.sum(np.abs(np.array(ms))**2,axis=0)
        m = extract_singlet_pairing(m) # matrix with pairings 
        m = mt + np.abs(np.array(m))**2 # singlet plus triplet
        return m
    elif mode=="both": # singlet and triplet with interference effects
        if m.shape[0]==4: # this is a quick fix for single site models
            m = m@np.conjugate(m.T)
            return np.array([[np.trace(m)]])
        else:
            raise NotImplementedError("the 'both' mode is only implemented "
                    "for single-site models")
    else:
        raise ValueError("unknown mode; the accepted ones are 'all', "
                "'singlet', 'triplet' and 'both'")



def extract_pairing_kmap(h,write=None,i=None,j=None,mode="all",**kwargs):
    """Extract the pairing in reciprocal space"""
    write = filewrite.resolve(write,False) # the call, else the global switch
    require_nambu(h,"the pairing k-map")
    h = get_anomalous_hamiltonian(h).get_dense() # the trace needs it dense
    if j is None: j = i # same site is the default
    if mode=="all": pass # do nothing 
    elif mode=="singlet": h = extract_singlet_hamiltonian(h) # singlet
    elif mode=="triplet": h = extract_triplet_hamiltonian(h) # triplet
    else:
        raise ValueError("unknown mode; the accepted ones are 'all', "
                "'singlet' and 'triplet'")
    fk = h.get_hk_gen() # Bloch Hamiltonian generator
    def f0(k):
        m = fk(k) # full k-dependent Hamiltonian
        if i is None: return np.trace(m@np.conjugate(m.T))/m.shape[0]
        else:
            raise NotImplementedError("a single pairing matrix element is not "
                    "implemented, only the trace over all of them")
        # return m[i,j] # return pairing
    from .. import spectrum
    (ks,ds) = spectrum.reciprocal_map(h,f0,write=write,**kwargs)
    return ks[:,0],ks[:,1],ds
#    dref = f0(np.random.random(3)) ; dref = dref/np.abs(dref) # reference
#    fr = lambda k: (f0(k)/dref).real # reference
#    fi = lambda k: (f0(k)/dref).imag # reference
#    from .. import spectrum
#    (ks,dsr) = spectrum.reciprocal_map(h,fr,write=write,**kwargs)
#    (ks,dsi) = spectrum.reciprocal_map(h,fi,write=write,**kwargs)
#    return ks[:,0],ks[:,1],dsr+1j*dsi


def extract_absolute_pairing(h,mode="singlet",nk=None):
    """Extract the absolute value of the SC order in the BZ, the square root
    of the mean of Tr D(k)^2 over the zone per component. The mean is a sum
    over the hoppings (zone_mean_square), so it is exact and nk has no
    effect"""
    h = get_anomalous_hamiltonian(h).get_dense() # the trace needs it dense
    if mode=="all" or mode=="both": pass # do nothing 
    elif mode=="singlet": h = extract_singlet_hamiltonian(h) # singlet
    elif mode=="triplet": h = extract_triplet_hamiltonian(h) # triplet
    else: # do nothing
        raise ValueError("unknown mode; the accepted ones are 'all', 'both', "
                "'singlet' and 'triplet'")
    return np.sqrt(np.mean(zone_mean_square(h))) # mean per component




def extract_absolute_spatial_pairing(h,mode="singlet",nk=None):
    """Extract the absolute value of the SC order in the BZ on each site. nk
    has no effect, as in extract_absolute_pairing"""
    h = get_anomalous_hamiltonian(h).get_dense() # overwrite Hamiltonian
    if mode=="all" or mode=="both": pass # do nothing
    elif mode=="singlet": h = extract_singlet_hamiltonian(h) # singlet
    elif mode=="triplet": h = extract_triplet_hamiltonian(h) # triplet
    else: # do nothing
        raise ValueError("unknown mode; the accepted ones are 'all', 'both', "
                "'singlet' and 'triplet'")
    out = zone_mean_square(h)
    from ..increase_hilbert import full2profile
    out = full2profile(h,out) # resum
    # full2profile has added the spin x electron-hole components of each
    # site, and every one of them contributes |Delta_i|**2, so dividing by
    # the number of components per site leaves |Delta_i|
    nc = h.intra.shape[0]//len(h.geometry.r) # components per site
    return np.sqrt(out.real/nc) # return the spatial profile



