# compute certain order parameters
import numpy as np

def st(h,nk=None,p=1):
    """The mean over the Brillouin zone of Tr D(k)^2, with D(k) the singlet
    (p=1) or the triplet (p=-1) pairing of h. The mean is the sum over the
    real-space hoppings (extract.zone_mean_square), so it is exact and nk
    has no effect"""
    from . import extract
    if p==1: h = extract.get_singlet_hamiltonian(h)
    elif p==-1: h = extract.get_triplet_hamiltonian(h)
    else:
        raise ValueError("the parity p must be 1 for the singlet or -1 for "
                "the triplet")
    return np.sum(extract.zone_mean_square(h)).real

def singlet(h,**kwargs): return st(h,p=1,**kwargs)

def triplet(h,**kwargs): return st(h,p=-1,**kwargs)
