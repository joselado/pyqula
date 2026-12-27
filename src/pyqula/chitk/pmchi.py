import numpy as np
from scipy.signal import fftconvolve

from ..check import require_hermitian
from ..filling import eigenvalues
from .chiAB import frequencies_and_broadening

# compute a response function using ultrafast routines, by
# ignoring matrix elements


def pmchi(h,energies=None,delta=None,nk=100):
    """Charge-charge response from the density of states D(E) alone, all the
    matrix elements taken as one,

    chi(w) = int dE dE' D(E) D(E') [f(E)-f(E')]/(E-E'-w+i delta)

    with the states below E=0 occupied, and a level at E=0 half filled, the
    limit of zero temperature. For a lattice with one orbital per cell it is
    the response averaged over the momentum q, which is the one of the
    density of a single site. D(E) is the one of the k-mesh with nk points
    per direction, and delta is the only broadening, by default 0.01 times
    the largest hopping. The default energies are 300 from -3 to 3 in the same
    units. A Hamiltonian with the
    Nambu spinor is refused, its levels are electrons and holes."""
    require_hermitian(h,"the response from the density of states")
    if h.has_eh:
        raise NotImplementedError("the response from the density of states is "
                "not implemented for a Hamiltonian with the electron-hole "
                "(Nambu) degree of freedom, whose hole levels it would count "
                "as electrons; chi.chiAB_q(h,q=[0.,0.,0.],mode='matrix') "
                "gives the density response between the sites of a "
                "superconductor")
    energies,delta = frequencies_and_broadening(h,energies,delta,ne=300,
            width=1e-2)
    es = eigenvalues(h,nk=nk)
    f = np.heaviside(-np.round(es,10),0.5) # occupations, up to rounding
    de = delta/40. # the step of the grid of energies, it resolves delta
    c = es/de - np.floor(np.min(es)/de) # the states in units of the step
    i = np.floor(c).astype(int)
    c = c - i # each state is shared by the two points next to it
    n = np.max(i) + 2
    nks = len(es)//h.intra.shape[0] # number of k-points
    def density(w): # number of states with the weights w, per k-point
        d = np.bincount(i,weights=w*(1.-c),minlength=n)
        return (d + np.bincount(i+1,weights=w*c,minlength=n))/nks
    # the number of pairs of an occupied and an empty state against their
    # distance in energy, the only thing that the denominator sees
    pairs = fftconvolve(density(1.-f),density(f)[::-1])
    x = np.arange(-n+1,n)*de
    eta = 1j*delta
    out = [np.sum(pairs*(1./(-x-w+eta) - 1./(x-w+eta))) for w in energies]
    return energies,np.array(out)
