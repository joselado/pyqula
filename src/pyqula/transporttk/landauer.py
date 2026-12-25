from .. import algebra
import numpy as np
from .. import green

dagger = algebra.dagger

# Landauer Buttiker formula

def landauer(HT,energy=0.0,delta=None,left_channel=None,right_channel=None,
             nk=None,imode=None):
    """The transmission of a junction with normal leads, Landauer formula.

    - left_channel, right_channel: projectors on some channels of the left
      and of the right lead, for the transmission from the first ones into
      the second ones, see smatrix.projected_transmission
    - nk, imode: the average over the transverse momentum of a 2D junction,
      see kaverage.k_average

    A junction with no central region, or with some channels selected, goes
    through the scattering matrix, which has a cell of each lead: the
    channels are those of the cell of a lead, and the central region can
    have other sites.

    With extra_delta_central, a broadening of the central cells only, some
    current is lost there. The result is the transmission into the right
    lead, and it is not the didv, which conserves the current."""
    if delta is None: delta = HT.delta # the heterostructure's own delta
    if HT.dimensionality==2: # average over the transverse momentum
        from .builder import PreparedSlices
        from .kaverage import k_average
        prepared = PreparedSlices(HT)
        f = lambda k: landauer(HT.generate(k,prepared=prepared),
                          energy=energy,delta=delta,
                          left_channel=left_channel,
                          right_channel=right_channel)
        return k_average(f,nk=nk,imode=imode,
                         what="the transmission at energy %g"%energy)
    if nk is not None or imode is not None:
        raise ValueError("nk and imode select the average over the "
                "transverse momentum of a 2d junction, and this one is 1d")
    no_central = HT.block_diagonal and len(HT.central_intra)==0
    if no_central or left_channel is not None or right_channel is not None:
        from .smatrix import projected_transmission
        return projected_transmission(HT,energy=energy,delta=delta,
                      left_channel=left_channel,right_channel=right_channel)
    if HT.block_diagonal: intra = HT.central_intra[0][0]
    else: intra = HT.central_intra
    iden = np.identity(intra.shape[0],dtype=complex) # create identity
    selfl = HT.get_selfenergy(energy,lead=0,delta=delta,pristine=False) # left Sigma
    selfr = HT.get_selfenergy(energy,lead=1,delta=delta,pristine=False) # right Sigma
    #################################
    # calculate Gammas 
    #################################
    gammar = 1j*(selfr-dagger(selfr))
    gammal = 1j*(selfl-dagger(selfl))
 
    #################################
    # dyson equation for the center
    #################################
    # central green function
    intra = HT.central_intra
    deltac = delta + HT.extra_delta_central # broadening of the central cells
    # full matrix
    if not HT.block_diagonal:
        heff = intra + selfl + selfr
        HT.heff = heff
        gc = (energy+1j*deltac)*iden - heff
        gc = algebra.inv(gc) # calculate inverse
        G = np.trace(gammar@gc@gammal@dagger(gc)).real
        return G
    # reduced matrix
    if HT.block_diagonal:
        # E - H - Sigma, block by block: only the three diagonals, so the
        # cost is linear in the number of cells (a deepcopy and a double
        # loop over the whole list of lists made it quadratic)
        from .smatrix import effective_tridiagonal_hamiltonian
        heff = effective_tridiagonal_hamiltonian(intra,selfl,selfr,
                                                 energy=energy,delta=deltac)
        # calculate green function
        gauss_inverse = green.gauss_inverse  # routine to invert the matrix
        # calculate only some elements of the central green function
        gcn1 = gauss_inverse(heff,len(heff)-1,0) # calculate element 1,n
        # and apply Landauer formula
        G = np.trace(gammar@gcn1@gammal@dagger(gcn1)).real
    return G # return transmission

