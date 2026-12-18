import numpy as np

from .algebra import isnumber,issparse
from . import algebra

is_number = isnumber

class MultiHopping():
    """Class for a multihopping"""
    def __init__(self,a):
        if type(a)==dict: # dictionary type
            self.dict = a # dictionary
        elif type(a)==MultiHopping: # multihopping type
            self.dict = a.dict # dictionary
        elif type(a)==np.ndarray or issparse(a) or type(a)==np.matrix:
            dd = dict() ; dd[(0,0,0)] = a
            self.dict = dd
        else:
            raise TypeError("a MultiHopping must be built from a dictionary, "
                    "another MultiHopping, or a single matrix")
    def __add__(self,a):
        if type(a)!=MultiHopping: return NotImplemented
        out = add_hopping_dict(self.dict,a.dict)
        out = MultiHopping(out) # create a new object
        return out
    def __mul__(self,a):
        if type(a)==MultiHopping:
            out = multiply_hopping_dict(self.dict,a.dict)
            out = MultiHopping(out) # create a new object
            return out
        elif isnumber(a):
            out = dict()
            for key in self.dict:
                out[key] = a*self.dict[key]
            out = MultiHopping(out) # create a new object
            return out
        else: return NotImplemented
    def __rmul__(self,a): 
        if isnumber(a): return self*a
        else: return NotImplemented
    def __neg__(self): return (-1)*self
    def __sub__(self,a): return self + (-a)
    def get_dict(self):
        return self.dict # dictionary
    def dot(self,a):
        """Compute the dot product"""
        a = MultiHopping(a) # as Multihopping
        return dot_hopping_dict(self.dict,a.dict) # dictionary
    def norm(self):
        """Norm of the MultiHopping"""
        return np.sqrt((self.dot(self)).real)
    def is_hermitian(self):
        dd = self - self.get_dagger()
        if dd.norm()>1e-7: return False
        else: return True
    def get_dagger(self):
        # the dagger of the block at R lives at -R, so every block is
        # written there, and a block whose partner at -R is absent still
        # has its dagger in the result
        out = dict()
        for key in self.dict:
            key2 = tuple(int(-k) for k in np.array(key,dtype=int))
            out[key2] = np.conjugate(self.dict[key].T)
        out = MultiHopping(out) # create a new object
        return out
    def copy(self):
        from copy import deepcopy
        return deepcopy(self)
    def is_zero(self):
        for key in self.dict:
            m = self.dict[key]
            if not algebra.is_zero(m): return False
        return True






def add_hopping_dict(hop1i,hop2i):
    """Multiply two hopping dictionaries"""
    # convert all the keys to tuples
    hop1,hop2 = dict(),dict()
    for key in hop1i: hop1[tuple(key)] = hop1i[key]
    for key in hop2i: hop2[tuple(key)] = hop2i[key]
    # now collect all the matrices
    out = dict() # create dictionary
    keys = [key1 for key1 in hop1]
    for key2 in hop2:
        if key2 not in keys: keys.append(key2) # store
    for key in keys:
        m = 0 # initialize
        if key in hop1 and key in hop2:
            # numpy broadcasts a 1x1 matrix into every entry of a larger
            # one, so two Hilbert spaces would add with no error
            s1,s2 = np.shape(hop1[key]),np.shape(hop2[key])
            if s1!=s2:
                raise ValueError("the sum of two sets of hoppings needs "
                        "matrices of the same shape, got "+str(s1)+" and "
                        +str(s2)+" in the cell "+str(key))
        if key in hop1: 
            m = (m + hop1[key]).copy()
        if key in hop2: 
            m = (m + hop2[key]).copy()
        out[key] = m.copy() # store
    return out


def dot_hopping_dict(hop1,hop2):
    """Multiply two hopping dictionaries"""
    out = dict() # create dictionary
    out = 0. # initialize
    keys = [key1 for key1 in hop1]
    for key2 in hop2:
        if key2 not in keys: keys.append(key2) # store
    for key in keys:
        if key not in hop1 or key not in hop2: continue # contributes zero
        m1,m2 = hop1[key],hop2[key]
        # entry by entry, without making a sparse matrix dense: the
        # Hermiticity check of a mean field goes through here, and turning
        # each matrix dense made it quadratic in the number of sites
        if issparse(m1): m = m1.conj().multiply(m2).sum()
        elif issparse(m2): m = m2.multiply(np.conjugate(np.asarray(m1))).sum()
        else: m = np.sum(np.conjugate(np.asarray(m1))*np.asarray(m2))
        out = out + m # add this contribution
    return out





def _max_abs(m):
    """Largest absolute entry of a dense or sparse matrix"""
    if issparse(m):
        if m.nnz==0: return 0.
        return np.max(np.abs(m.data))
    m = np.asarray(m)
    if m.size==0: return 0.
    return np.max(np.abs(m))


def multiply_hopping_dict(hop1,hop2):
    """Multiply two hopping dictionaries"""
    out = dict() # create dictionary
    for key1 in hop1:
        for key2 in hop2:
            key = tuple(np.array(key1) + np.array(key2))
            a,b = hop1[key1],hop2[key2]
            m = a@b # multiply
            # drop a product that is zero up to rounding, relative to the
            # size of its factors, so that small hoppings are kept
            scale = _max_abs(a)*_max_abs(b)*a.shape[1]
            if _max_abs(m)>1e-13*scale: # if non-zero
                if key in out: out[key] = out[key] + m # add
                else: out[key] = m # store
    return out # return output




def direct_sum_hopping_dict(hop1,hop2):
    """Perform the direct sum of two hopping dictionaries"""
    from .algebra import direct_sum
    out = dict() # create dictionary
    keys = [key1 for key1 in hop1]
    keys2 = [key1 for key1 in hop2]
    zero1 = 0.*hop1[keys[0]] # initialize as zero
    zero2 = 0.*hop2[keys2[0]] # initialize as zero
    for key2 in hop2:
        if key2 not in keys: keys.append(key2) # store
    for key in keys:
        if key in hop1: m1 = hop1[key]
        else: m1 = zero1
        if key in hop2: m2 = hop2[key]
        else: m2 = zero2
        out[key] = direct_sum([m1,m2]) # store
    return out
