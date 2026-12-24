from . import filewrite
from . import keywords
import numpy as np
import scipy.linalg as lg
from . import algebra
from .ldos import spatial_dos,write_ldos
import os
from . import filesystem as fs
from . import parallel
from .check import require_hermitian,require_index

def evolve_local_state(h,i=0,ts=np.linspace(0.,20.,300),
        mode="chi",write=None):
    """Evolve an excitation that is localized in the orbital i at t=0, in a
    finite system with its states below E=0 occupied. Return the times and
    the profile over the sites at each of them, one row per time.

    mode: "chi" is the modulus of the connected density-density correlator
    <n_j(t) n_i(0)>, "green" the density of an electron put in the orbital i,
    projected on the occupied states and evolved in time"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.dimensionality!=0: # only for 0d
        raise ValueError("the time evolution is only implemented for 0d "
                "Hamiltonians")
    mode = keywords.canonical(mode,_EVOLUTIONS) # any case
    if mode not in _EVOLUTIONS:
        raise ValueError("unknown mode %r of evolve_local_state; the accepted "
                "modes are %s"%(mode,", ".join(repr(m) for m in _EVOLUTIONS)))
    evol = _EVOLUTIONS[mode](h,i=i) # the function that does time evolution
    g = h.geometry
    outs = [] # the state at every time
    for t in ts: # loop over ts
        out = evol(t) # do the evolution
        outs.append(spatial_dos(h,out)) # resum if necessary
    if write:
        fs.rmdir("MULTITIMEEVOLUTION") # remove folder
        fs.mkdir("MULTITIMEEVOLUTION") # create folder
        fo = open("MULTITIMEEVOLUTION/MULTITIMEEVOLUTION.TXT","w")
        for (t,out) in zip(ts,outs): # loop over ts
            name = "TIMEEVOLUTION_T_"+str(t)+"_.OUT" # name
            name2 = "MULTITIMEEVOLUTION/"+name # name
            write_ldos(g.x,g.y,out,output_file=name2) # write the LDOS
            fo.write(name+"\n") # write this file
        fo.close()
    return np.array(ts),np.array(outs) # one row per time




def evolve_green(h,i=0):
    """Return the Green function evolution"""
    if h.dimensionality!=0: # only for 0d
        raise ValueError("the Green's function evolution is only implemented "
                "for 0d Hamiltonians")
    require_hermitian(h,"the time evolution")
    # create the vector
    v0 = np.zeros(h.intra.shape[0]) # zero dimensional
    v0[i] = 1.0
    # now do the time evolution
    (es,vs) = algebra.eigh(h.intra) # diagonalize
    vs = vs.T # eigenvectors
    vs = vs[es<0.0,:] # get the eigenvectors
    es = es[es<0.0]
    ws = np.array([np.conjugate(iv[i]) for iv in vs]) # weights
    def evol(t):
        phi = np.exp(1j*es*t) # complex phases
        out2 = np.array([iw*iv*iphi for (iw,iv,iphi) in zip(ws,vs,phi)])
        out = np.zeros(v0.shape[0]) 
        out += np.abs(np.sum(out2,axis=0))**2 # sum over eigenvectors
        return out
    return evol





def evolve_chi(h,i=0):
    """Return a function of the time t, the modulus of the connected
    density-density correlator <n_j(t) n_i(0)> of the orbital i with every
    orbital j. It is the sum over the electron-hole pairs, a below b,

    sum_ab (f_a - f_b) <a|n_i|b><b|n_j|a> exp(i(e_a-e_b)t)

    the part of chi.chargechi_row at negative frequencies, transformed to
    time. A finite system has finitely many pairs, so the sum is exact and
    the correlator does not decay. Two degenerate states have no dynamics
    and are left out"""
    from .chi import occupation,DEGENERATE_TOL
    require_hermitian(h,"the time evolution")
    (es,vs) = algebra.eigh(h.intra) # eigenvectors as columns
    require_index(i,len(es),"orbitals")
    fs = np.array([occupation(e,1e-7) for e in es]) # as in chi.chargechi_row
    pairs = (es[None,:]-es[:,None])>=DEGENERATE_TOL # a (row) below b (column)
    amp = np.conjugate(vs[i,:])[:,None]*vs[i,:][None,:] # <a|n_i|b>
    amp = amp*(fs[:,None]-fs[None,:])*pairs # weight of every pair
    def evol(t):
        va = vs*np.exp(1j*es*t)[None,:] # states with their phases
        return np.abs(np.sum((va@amp)*np.conjugate(va),axis=1))
    return evol


# the evolutions of evolve_local_state, by the name its mode= selects
_EVOLUTIONS = {"chi":evolve_chi,"green":evolve_green}
