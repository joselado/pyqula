import numpy as np


def keldysh(v0=1.0,alpha=1.0,rcut=10.):
    """Keldysh potential of a two-dimensional dielectric, in the closed form
    of Phys. Rev. B 84, 085406 with the screening length alpha,

        V(r) = -v0/alpha [log(r/(r+alpha)) + (gamma - log 2) exp(-r/alpha)]

    as a function V(r1,r2) of two positions. It is zero beyond rcut, where a
    pair at exactly rcut is kept, and at zero distance, where the potential
    diverges: the onsite interaction is given apart, as U."""
    tol = 1e-6 # the length of a bond is known up to rounding
    def fout(r1,r2=np.array([0.,0.,0.])):
        dr = np.array(r1)-np.array(r2)
        r = np.sqrt(dr.dot(dr))
        if r<tol or r>rcut+tol: return 0.
        out = np.log(r/(r+alpha)) + (0.5772 - np.log(2))*np.exp(-r/alpha)
        return -v0*out/alpha
    return fout # return function
