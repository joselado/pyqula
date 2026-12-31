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

    mode: "chi" is the connected density-density correlator of evolve_chi. Its
    value on the site j is the sum over the spin s of the moduli
    |<n_js(t) n_i(0)>|, not the modulus of the sum over the spin. "green" is
    the density of an electron put in the orbital i, projected on the occupied
    states and evolved in time"""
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
    """Return a function of the time t, the density of an electron put in the
    orbital i at t=0 and projected on the occupied states a,

    |sum_a <j|a> exp(-i e_a t) <a|i>|^2

    in every orbital j"""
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
        phi = np.exp(-1j*es*t) # complex phases
        out2 = np.array([iw*iv*iphi for (iw,iv,iphi) in zip(ws,vs,phi)])
        out = np.zeros(v0.shape[0]) 
        out += np.abs(np.sum(out2,axis=0))**2 # sum over eigenvectors
        return out
    return evol





def evolve_chi(h,i=0):
    """Return a function of the time t, the modulus of the connected
    density-density correlator <n_j(t) n_i(0)> of the orbital i with every
    orbital j. It is the sum over the electron-hole pairs,

    A_j(t) = sum_ab (f_a - f_b) <a|n_j|b><b|n_i|a> exp(i(e_a-e_b)t)

    with e_a below e_b and occupations f. A finite system has finitely many
    pairs, so the sum is exact and the correlator does not decay. Two
    degenerate states have no dynamics and are left out.

    In a Nambu Hamiltonian the correlator has a normal and an anomalous
    contraction. The normal one is A_j of the electron orbital j, and the
    anomalous one is minus A_j' of the hole j' of the same orbital, so in the
    basis (c_up, c_dn, c_dn^dag, -c_up^dag) of a site the two values are
    |A_0 - A_3| for the spin up and |A_1 - A_2| for the spin down. They are
    given in the electron entries, and the hole entries are zero"""
    from .chi import occupation
    from .chitk.chiAB import degenerate_tol
    from .topologytk.green import scaled_energy
    require_hermitian(h,"the time evolution")
    (es,vs) = algebra.eigh(h.intra) # eigenvectors as columns
    require_index(i,len(es),"orbitals")
    T = scaled_energy(h,1e-7) # as in chi.chargechi_row
    fs = np.array([occupation(e,T) for e in es])
    # a (row) below b (column)
    pairs = (es[None,:]-es[:,None])>=degenerate_tol(h)
    amp = vs[i,:][:,None]*np.conjugate(vs[i,:])[None,:] # <b|n_i|a>
    amp = amp*(fs[:,None]-fs[None,:])*pairs # weight of every pair
    def evol(t):
        va = vs*np.exp(-1j*es*t)[None,:] # states evolved in time
        out = np.sum((np.conjugate(va)@amp)*va,axis=1) # <a|n_j|b>
        if h.has_eh: # the hole of c_up is the last entry of its site
            out = out.reshape(-1,4)
            out = out - out[:,::-1] # normal plus anomalous contraction
            out[:,2:4] = 0. # the holes are the same operators
            out = out.reshape(-1)
        return np.abs(out)
    return evol


# the evolutions of evolve_local_state, by the name its mode= selects
_EVOLUTIONS = {"chi":evolve_chi,"green":evolve_green}
