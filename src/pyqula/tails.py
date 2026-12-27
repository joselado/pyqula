import numpy as np
from . import algebra
from .algebratk.lapackeigh import lapack_eigh
from numba import jit
from .htk.matrixcomponent import full2profile


def hamiltonian_tails(h,discard=None):
    """The energies and the inverse localization lengths of the states of a
    finite chain h, whose sites are in the order of the chain. The length is
    the one of the density of a state on the sites, which sums the spin and
    the electron and hole components. It is infinite for a state
    whose density away from its maximum is below 1e-10.

    discard(w) leaves out the states for which it is true, from the
    amplitude w of the state on each site, the square root of its density"""
    n = len(h.geometry.r) # number of sites
    if n<4: # the fit goes up to half of the chain
        raise ValueError("the localization length of the states needs a chain "
                "of at least 4 sites, to fit the decay of the density, and "
                "this one has "+str(n))
    es,ws = lapack_eigh(algebra.todense(h.intra)) # diagonalize matrix
    ws = np.sqrt(full2profile(h,np.abs(ws)**2)).T # one state per row
    if discard is not None: # if there is a discard function
      wout = []
      eout = []
      for (e,w) in zip(es,ws): # loop over waves
        if not discard(w): # check if this wave is discarded 
          wout.append(w) # store wave
          eout.append(e) # store wave
      ws = np.array(wout) # store
      es = np.array(eout) # store
    ls = np.array([loclength([w]) for w in ws]) # localization length
#    np.savetxt("TAILS.OUT",np.matrix([es,ls]).T)
    return (es,ls) # return data
    



def tails(vs):
  """The density of each wave of vs against the distance to its maximum, up
  to half of the chain, see tails_python_jit"""
  return tails_python(vs) # python function



def loclength(vs):
    """The slope of the log of the density against the distance to its
    maximum, the average over the waves of vs"""
    dsv = tails(vs) # return all the tails
    def get(cutoff):
        """Compute the tails for a single cutoff"""
        ds = np.mean(dsv,axis=0) # average over waves
        ns = np.arange(len(ds)) # distance to the maximum, in sites
        # this is a wway of discardinig too smmall elements
        # there could be better ways of doing it
        # the distances of the ones that are kept, since the state can have
        # zeros in between, as the edge state of an SSH chain
        ns,ds = ns[ds>cutoff],ds[ds>cutoff] # only sizable elements
        if len(ds)<2: return np.inf # only the maximum is left
        # now do the fit
        out = np.log(ds) # log of the density
        ps = np.polyfit(ns,out,1) # make a fit
        return -ps[0] # return the slope
    cutoffs = [1e-6,1e-7,1e-8,1e-9,1e-10] # several cutoff
    cutoffs = [1e-10] # one cutoff
    ps = np.array([get(c) for c in cutoffs])
#    print(np.sqrt(np.mean((np.mean(ps)-ps)**2)))
    return np.mean(ps) # return the average








def tails_python(vs):
    """Python implementation of tails"""
    vs = np.array(vs)
    out = np.zeros((vs.shape[0],vs.shape[1]//2)) 
    return tails_python_jit(vs,out)



@jit(nopython=True,cache=True)
def tails_python_jit(vs,out):
    """The density of each wave of vs at the distance j to its maximum, the
    average over the sites at that distance. Close to the end of the chain
    there is only one, since a finite chain does not continue at its other
    end."""
    ii = 0 # counter
    for v in vs: # loop over wavefunctions
        d = (v*np.conjugate(v)).real # density
        n = len(d) # size of the array
        nmax = np.argmax(d) # index with the maximum
        ds = np.zeros(n//2) # density at each distance to the maximum
        ds[0] = d[nmax] # the maximum itself, a single site
        for j in range(1,n//2): # loop over distances
            total,sites = 0.,0 # density and number of sites at this distance
            if nmax+j<n: # the chain has a site on the right
                total += d[nmax+j]
                sites += 1
            if nmax-j>=0: # the chain has a site on the left
                total += d[nmax-j]
                sites += 1
            ds[j] = total/sites # one of the two sides always exists
        out[ii,:] = ds[:]
        ii += 1 # increase counter
    return out # return array


