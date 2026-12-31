import numpy as np
import random

from ..neighbor import shell_starts,shell_windows,_ROUND
from ..specialhopping import cells_within


class Alloy():
    """Alloy object, based on geometry"""
    def __init__(self,g):
        """Initialize the object"""
        self.dimensionality = g.dimensionality
        self.r = g.r.copy()
        self.n = len(self.r)
        self.a1 = g.a1
        self.a2 = g.a2
        self.a3 = g.a3
        self.specie = [0 for ri in self.r] # specie index
        self.nspecie = 1 # number of species
        self.setup_distances()
        self.fenergy = lambda d,i,j: 0.0
        self.setup_interaction()
    def setup_distances(self,cut=8.):
        """Store the distances of the neighbor shells closer than cut, which
        is also the range of an interaction given as a function"""
        self.cut = cut
        self.ds = setup_distances(self,cut=cut) # store the shells
    def setup_interaction(self,f=None):
        """Set the interaction between two sites: an array f[n,i,j], the
        energy between the species i and j on the neighbor shell n, counted
        from 0, a dictionary (i,j,n) -> energy with the shell n counted from
        1, or a function f(d2,i,j) of the squared distance and the two
        species, summed over the sites closer than the cut of
        setup_distances. A pair of species that a dictionary does not name
        has no energy"""
        if f is None:
            self.get_energy_i = lambda ii: get_energy_i(self,self.fenergy,ii)
        elif callable(f): # input is a function
            self.get_energy_i = lambda ii: get_energy_i(self,f,ii)
        else:
            self.get_energy_i = lambda ii: wrapper_get_energy_i(self,ii,f)
    def get_energy(self):
        return get_energy(self)
    def set_species(self,s):
        self.specie = np.array(s) # specie index
        self.nspecie = len(np.unique(self.specie)) # number of species
    def minimize_energy(self,**kwargs):
        minimize_energy(self,**kwargs)
    def supercell(self,n):
        supercell(self,n)
    def write(self):
        write(self)
    def randomize(self,sp):
        """Randomize species"""
        ss = [0 for i in range(len(self.r))]
        n = len(self.r) # number of sites
        if sum(sp)!=n:
            raise ValueError("the number of atoms of each species must add up "
                    "to the number of sites")
        if len(sp)!=2:
            raise ValueError("only binary alloys are implemented, so two "
                    "species counts are expected")
        ones = random.sample(range(0,n),sp[1])
        for o in ones: ss[o] = 1
        self.set_species(ss)

     


def cells_within_shifts(self,d):
    """The lattice vectors, one per row, of the cells that can hold a site
    closer than d to a site of the cell, the cell itself first"""
    cells = np.array(cells_within(self,d),dtype=float)
    return cells@np.array([self.a1,self.a2,self.a3])


def setup_distances(self,cut=8.):
    """The distances of the neighbor shells closer than cut, one per shell
    (neighbor.shell_starts), among the sites of all the cells within cut"""
    ds = np.zeros(0)
    for shift in cells_within_shifts(self,cut):
        r2 = self.r + shift
        d = np.linalg.norm(self.r[:,None,:]-r2[None,:,:],axis=2)
        d = np.round(d[d<cut-1e-6],_ROUND)
        ds = np.unique(np.concatenate([ds,d])) # sorted
    return shell_starts(ds[ds>0.]) # without a site with itself



def get_energy(self,**kwargs):
    """Compute all the possible distances"""
    eout = 0.0
    r = self.r
    for ii in range(len(r)):
      eout += self.get_energy_i(ii,**kwargs)
    return eout 

def get_energy_i(self,f,ii,**kwargs):
    eout = 0.0
    r = self.r
    for jj in range(len(r)):
        eout += get_energy_ij(self,f,ii,jj,**kwargs)
    return eout



def get_energy_ij(self,f,ii,jj):
    """Energy of the site ii with the site jj and its images closer than
    self.cut, f(d2,si,sj) being the energy at a squared distance d2"""
    d = self.r[ii] - self.r[jj] - cells_within_shifts(self,self.cut)
    d2 = np.sum(d*d,axis=1)
    si,sj = self.specie[ii],self.specie[jj]
    return sum(f(x,si,sj) for x in d2[np.sqrt(d2)<self.cut-1e-6])


def different_random_index(self):
    """Two random sites with different species"""
    while True:
       ii = np.random.randint(0,self.n)
       jj = np.random.randint(0,self.n)
       if self.specie[ii]!=self.specie[jj]: return (ii,jj)


def minimize_energy(self,n=1000,mode="random",**kwargs):
    """Minimize the energy"""
    if len(np.unique(self.specie))<2:
        raise ValueError("the energy is minimized by swapping two different "
                "species, and this alloy has only one; give them with "
                "set_species or randomize")
    if mode=="random":
      eold = self.get_energy()
      for i in range(n):
          (ii,jj) = different_random_index(self)
          eold = single_update(self,eold,ii,jj,**kwargs)
    elif mode=="brute":
        def itene():
          eold = self.get_energy()
          for i in range(self.n):
            for j in range(self.n):
                if self.specie[i]==self.specie[j]: continue # next one
                eold = single_update(self,eold,i,j,**kwargs) # compute
          return eold
        eold = self.get_energy()
        while True:
            enew = itene() # iterate
            if eold-enew<=1e-9*abs(eold): break # no swap lowers it
            eold = enew
    else: # not recognized
        raise ValueError("unknown mode; minimize_energy accepts 'random' and "
                "'brute'")

def single_update(self,eold,ii,jj,T=1e-7):
        s = self.specie.copy()
        sold = self.specie.copy()
        s[ii] = sold[jj]
        s[jj] = sold[ii]
        eijold = self.get_energy_i(ii) + self.get_energy_i(jj)
        self.specie = s # rewrite
        eijnew = self.get_energy_i(ii) + self.get_energy_i(jj)
        de = (eijnew - eijold)*2
        e = eold + de
        p = np.random.random()
        if de<0.0 or np.exp(-de/T)>p: # accept
            eold = e
            sold = s
            self.specie = s
            print("New energy ",e)
        else: self.specie = sold # next try
        return eold


from numba import jit

@jit(nopython=True,cache=True)
def fn_get_energy_i(r,s,shifts,ii,em,dmin,dmax):
    """Energy of site ii with its neighbors, em[n] being the interaction
    of the pairs whose distance is between dmin[n] and dmax[n], and shifts
    the lattice vectors of the cells that hold them"""
    etot = 0.0
    nn = len(em) # number of shells
    reach = np.max(dmax) # maximum distance
    ri = r[ii]
    si = int(s[ii])
    for jj in range(len(r)): # loop over positions
      rj = r[jj]
      sj = int(s[jj])
      for ic in range(len(shifts)): # loop over cells
        d = ri - rj - shifts[ic]
        dd = np.sqrt(np.sum(d*d))
        if dd>reach: continue # too far
        for nni in range(nn-1,-1,-1): # the farther shell first
            if dmin[nni]<=dd<=dmax[nni]: # this neighbor
              etot = etot + em[nni][si][sj]
              break
    return etot # return distances


def wrapper_get_energy_i(self,ii,f):
  ns = 1 + int(np.max(self.specie)) # one row for each species label
  if type(f) is dict: # with the species of now, that can be set after it
      f = dict2array(f,ns=max([ns] + [1+max(i,j) for (i,j,n) in f]))
  f = np.array(f) # to array
  if len(f.shape)==2: f = np.array([f]) # redefine
  nn = len(f) # number of shells
  if nn>0 and min(f.shape[1:])<ns:
      raise ValueError("the interaction is an array for "
              +str(min(f.shape[1:]))+" species, and the species of this alloy "
              "go up to the label "+str(ns-1))
  if nn>len(self.ds):
      raise ValueError("the interaction has "+str(nn)+" neighbor shells, and "
              "this alloy has "+str(len(self.ds))+" closer than "
              +str(self.cut)+"; reach more of them with "
              "setup_distances(cut=...)")
  if nn==0: return 0.0 # no interaction
  dmin,dmax = shell_windows(self.ds[:nn])
  shifts = cells_within_shifts(self,np.max(dmax))
  return fn_get_energy_i(self.r,np.array(self.specie),shifts,ii,f,dmin,dmax)




def supercell(self,n):
    """Repeat the cell n times along each periodic direction"""
    ro = []
    so = []
    ns = [n]*self.dimensionality + [1]*(3-self.dimensionality)
    for i in range(ns[0]):
      for j in range(ns[1]):
        for k in range(ns[2]):
            for ii in range(len(self.r)):
                ri = self.r[ii] +i*self.a1 + j*self.a2 + k*self.a3
                ro.append(ri)
                so.append(self.specie[ii])
    self.r = np.array(ro)
    self.a1 = ns[0]*self.a1
    self.a2 = ns[1]*self.a2
    self.a3 = ns[2]*self.a3
    self.n = len(self.r)
    self.set_species(so)
    self.setup_distances(cut=self.cut)




def write(self,scale=1.0):
    r = self.r/scale
    np.savetxt("ALLOY.OUT",np.array([r[:,0],r[:,1],r[:,2],self.specie]).T)
    f = open("ATOMS.OUT","w")
    for i in range(len(r)):
        s = "S"+str(int(self.specie[i]))
        f.write(s+"   ")
        for ix in r[i]: f.write(str(ix)+"  ")
        f.write("\n")
    f.close()



def dict2array(d,ns=None):
    """Transform a dictionary into an array"""
    nn = max([di[2] for di in d],default=0) # number of neighbors
    if ns is None:
      ns = 1+max([max(di[0],di[1]) for di in d]) # number of species
    m = [np.zeros((ns,ns)) for i in range(nn)] # initialize
    for di in d:
        m[di[2]-1][di[0],di[1]] = d[di] # store value
        m[di[2]-1][di[1],di[0]] = d[di] # store value
    return np.array(m)


def array2dict(v):
    d = dict()
    for ni in range(len(v)):
        for i in range(len(v[ni])):
          for j in range(len(v[ni])):
              d[(i,j,ni+1)] = v[ni][i][j]
    return d



