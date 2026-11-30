from ..heterostructures import create_leads_and_central_list
from ..heterostructures import Heterostructure
from ..algebra import dagger
import numpy as np


def build(left=None,right=None,central=None,**kwargs):
    """Create a heterostructure, works also for 2d"""
  #  if central is None: central = [h1,h2] # list
    if left is None or right is None:
        raise ValueError("a heterostructure needs both leads, pass them as "
                "left and right")
    h1,h2 = left,right
    if central is None: central = [] # list
    # make the Hamiltonians compatible
    from ..htk.mode import make_compatible
    h1 = make_compatible(h1,h2)
    h2 = make_compatible(h2,h1)
    central = [make_compatible(hi,h1) for hi in central]   
    ###############
    if h1.dimensionality==h2.dimensionality: # same dimensionality
        if h1.dimensionality==1: # one dimensional
          return create_leads_and_central_list(h2,h1,central,**kwargs) # standard way
        elif h1.dimensionality==2:  # two dimensional
          hout = Heterostructure() # create
          hout.Hr = h2.copy() # store Hamiltonian
          hout.Hl = h1.copy() # store Hamiltonian
          hout.central_hamiltonians = [hc.copy() for hc in central]
          hout.build_kwargs = kwargs # passed on to the 1D junction at each k
          hout.dimensionality = 2 # two dimensional
          # hout.generate(k) builds the 1D junction at each k from these,
          # see junction_at_k
          return hout
        else:
            raise NotImplementedError("a 2d heterostructure needs both leads "
                    "to be 2d")
    else:
  # this is a temporal fix
        if h1.dimensionality==1 and h2.dimensionality==2: # 1D to 2D
            if len(central)!=0:
                raise NotImplementedError("a central region is not "
                        "implemented for a 1d lead coupled to a 2d one")
            h2t = h2.get_1dh(0.) # create a 1D Hamiltonian
            HT = build(h1,h2t,central=central,**kwargs) # create a fake HT
            HT0 = HT.copy() # copy the HT
            def get_selfenergy(energy,nk=40,lead=0,delta=HT.delta,**kwargs):
                if lead==0: return HT0.get_selfenergy(energy,lead=lead,
                                            delta=delta,
                                         **kwargs) # default
                elif lead==1:
                    from .. import green
                    gf = green.bloch_selfenergy(h2,energy=energy,
                                           nk=nk,mode="adaptive",
                                           delta=delta)[0]
                    gamma = dagger(HT0.left_inter)
                    return gamma@gf@dagger(gamma)
                else:
                    raise ValueError("a heterostructure has two leads, so "
                            "lead must be 0 or 1")
            HT.get_selfenergy = get_selfenergy # overwrite
            HT.block_diagonal = False # block diagonal
            HT.central_intra = h1.intra # intra cell
            HT.right_coupling = dagger(HT.left_coupling)
            return HT
        raise NotImplementedError("this combination of lead dimensionalities "
                "is not implemented; the leads must both be 1d, both be 2d, "
                "or be a 1d one coupled to a 2d one")




# the settings of a junction, set on the object after it is built, that the
# selfenergies and the Green's functions of a 1D junction read
slice_settings = ("delta","scale_lc","scale_rc",
                  "extra_delta_left","extra_delta_right","extra_delta_central",
                  "use_minimal_selfenergy","minimal_selfenergy_gamma",
                  "interpolated_selfenergy","selfgen")


def junction_at_k(HT,k):
    """The 1D junction at the momentum k along the interface of the 2D
    junction HT. It is built from the leads and the central part that HT
    holds, and takes the settings of HT (slice_settings: the broadening,
    the coupling scales, the extra broadenings, the model selfenergy), so
    a copy of HT, or HT after set_coupling, gives its own junctions."""
    if HT.dimensionality!=2:
        raise ValueError("the junction at a momentum k is only defined for "
                "a 2d junction, and this one has dimensionality "
                +str(HT.dimensionality))
    h1p = HT.Hl.get_1dh(k)
    h2p = HT.Hr.get_1dh(k)
    centralp = [hc.get_1dh(k) for hc in HT.central_hamiltonians]
    out = create_leads_and_central_list(h2p,h1p,centralp,**HT.build_kwargs)
    for name in slice_settings:
        if hasattr(HT,name): setattr(out,name,getattr(HT,name))
    return out # one dimensional heterostructure








def get_reflection_normal_lead(ht,s):
    """Get reflection matrix of the normal lead"""
    r1,r2 = s[0][0],s[1][1] # get the reflection matrices
    get_eh = ht.get_eh_sector # function to read either electron or hole
    # select the normal lead
    # r1 is normal
    if np.sum(np.abs(get_eh(ht.left_intra,i=0,j=1)))<0.0001: r = r1
    elif np.sum(np.abs(get_eh(ht.right_intra,i=0,j=1)))<0.0001: r = r2
    else:
        raise ValueError("the normal-lead reflection matrix needs one of the "
                "two leads to be normal, and both of them are superconducting")
    return r
















