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
            # the formulas of this junction take dense matrices
            h1.turn_dense()
            h2.turn_dense()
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
            def get_selfenergy_batch(energies,**kwargs):
                raise NotImplementedError("the Floquet-Keldysh current is "
                        "not implemented for a 1d lead coupled to a 2d one, "
                        "so the two leads cannot be both superconducting; "
                        "a LocalProbe(h2d,lead=h1d) has it, for a probe on a "
                        "site of a 2d system")
            HT.get_selfenergy = get_selfenergy # overwrite
            HT.get_selfenergy_batch = get_selfenergy_batch # of the slice
            HT.integrated_lead = True # its selfenergy needs a finite delta
            HT.block_diagonal = False # block diagonal
            # the central cell and the one at the contact, where the
            # selfenergy of the 2D lead acts, are cells of the 1D lead
            HT.central_intra = h1.intra
            HT.right_intra = h1.intra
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


class PreparedSlices():
    """What the k-slices of a 2D junction share at every k, built once:
    for each of the 2D Hamiltonians (left lead, right lead, central ones)
    its non-multicell form, its prepared chain (htk.kchain.prepare_kchain)
    and a 1D template, h.get_1dh(0.). The slice at k is then a shallow
    copy of the template with the intra and inter of kchain at k, the
    same matrices h.get_1dh(k) gives, without the copy of the whole
    Hamiltonian that get_1dh makes. It holds the matrices of the
    Hamiltonians, so it is valid only while they are not changed: it is
    built inside one call (a didv, a k-map) and dropped after it."""
    def __init__(self,HT):
        from ..htk.kchain import prepare_kchain
        def entry(h):
            if h.is_multicell: h = h.get_no_multicell()
            return (h,prepare_kchain(h),h.get_1dh(0.))
        self.left = entry(HT.Hl)
        self.right = entry(HT.Hr)
        self.central = [entry(hc) for hc in HT.central_hamiltonians]
    def slice(self,which,k):
        """The 1D Hamiltonian at k of one entry, read only"""
        from copy import copy
        from ..htk.kchain import kchain
        (h,prepared,template) = which
        k = np.array(k,dtype=float).reshape(-1) # as get_1dh reads it
        k = np.concatenate([k,np.zeros(max(3-len(k),0))])
        out = copy(template) # shares everything but intra and inter
        out.intra,out.inter = kchain(h,prepared=prepared,k=k)
        return out


def junction_at_k(HT,k,prepared=None):
    """The 1D junction at the momentum k along the interface of the 2D
    junction HT. It is built from the leads and the central part that HT
    holds, and takes the settings of HT (slice_settings: the broadening,
    the coupling scales, the extra broadenings, the model selfenergy), so
    a copy of HT, or HT after set_coupling, gives its own junctions.
    prepared is PreparedSlices(HT), when the caller builds many slices of
    a junction it does not change in between."""
    if HT.dimensionality!=2:
        raise ValueError("the junction at a momentum k is only defined for "
                "a 2d junction, and this one has dimensionality "
                +str(HT.dimensionality))
    if prepared is None: # one slice, the plain way
        h1p = HT.Hl.get_1dh(k)
        h2p = HT.Hr.get_1dh(k)
        centralp = [hc.get_1dh(k) for hc in HT.central_hamiltonians]
    else:
        h1p = prepared.slice(prepared.left,k)
        h2p = prepared.slice(prepared.right,k)
        centralp = [prepared.slice(c,k) for c in prepared.central]
    out = create_leads_and_central_list(h2p,h1p,centralp,**HT.build_kwargs)
    for name in slice_settings:
        if hasattr(HT,name): setattr(out,name,getattr(HT,name))
    return out # one dimensional heterostructure








def _lead_matrices_superconducting(intra,inter):
    """Whether a lead given only by its two matrices has pairing: the
    electron-hole blocks of the onsite and of the inter-cell matrix,
    relative to the size of those matrices, so that a pairing on the
    bonds (p-wave, d-wave) and a weak pairing both count"""
    from .. import algebra
    from ..superconductivity import get_eh_sector
    ms = [algebra.todense(m) for m in (intra,inter)]
    scale = max(np.max(np.abs(m)) for m in ms)
    if scale==0.: return False
    eh = max(np.max(np.abs(get_eh_sector(m,i=i,j=j)))
             for m in ms for (i,j) in ((0,1),(1,0)))
    return eh>1e-10*scale


def _is_superconducting_lead(ht,side):
    """Whether the left or the right lead of ht carries a pairing. The
    lead Hamiltonian, stored as Hl and Hr by heterostructures.build, is
    read with didv._lead_is_superconducting, which reads every hopping;
    a junction without it is read from its lead matrices"""
    h = getattr(ht,"Hl" if side=="left" else "Hr",None)
    if h is not None:
        from .didv import _lead_is_superconducting
        return _lead_is_superconducting(h)
    return _lead_matrices_superconducting(getattr(ht,side+"_intra"),
                                          getattr(ht,side+"_inter"))


def get_reflection_normal_lead(ht,s):
    """The reflection matrix of the normal lead, s[0][0] for the left one
    and s[1][1] for the right one, the left one when both are normal.
    The choice used to read the onsite pairing of the left lead alone, so
    a lead with its pairing on the bonds (px) on the left was taken as the
    normal one, and the conductance of a P-N junction was 6.6e-12 where
    the N-P one is 4 (bug_audit_12.md #14)"""
    if not _is_superconducting_lead(ht,"left"): return s[0][0]
    if not _is_superconducting_lead(ht,"right"): return s[1][1]
    raise ValueError("the normal-lead reflection matrix needs one of the "
            "two leads to be normal, and both of them are superconducting")
















