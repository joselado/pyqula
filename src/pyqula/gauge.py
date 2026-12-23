import numpy as np

def to_canonical_gauge(self,m,k):
    """The matrix m of the cell gauge of h.get_hk_gen() at k in the
    canonical gauge, U^dagger m U with the phase of every orbital taken
    from the position of its site (topologytk.green.canonical_phases)"""
    from .topologytk.green import canonical_phases
    U = np.diag(canonical_phases(self,k))
    Ud = np.conjugate(U.T) # dagger
    out = Ud@m@U # redefine matrix
    return out


def hamiltonian_gauge_transformation(h,phis):
    ho = h.copy()
    phis = np.array(phis)
    if len(phis)!=len(h.geometry.r):
        raise ValueError("the gauge transformation needs one phase per site, "
                "got a different number of phases than sites in the geometry")
    U = np.diag(np.exp(1j*np.pi*2*phis)) # create the 
    U = ho.spinless2full(U) # increase the space if necessary
    Uh = np.conjugate(U.T) # transpose
    ho.modify_hamiltonian_matrices(lambda m: U@m@Uh)
    return ho



