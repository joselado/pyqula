from ..heterostructures import create_leads_and_central_list
from ..heterostructures import Heterostructure
from ..algebra import dagger
import numpy as np


def build(left=None,right=None,central=None,**kwargs):
    """Create a junction between the leads left and right, both 1d, both
    2d, or a 1d one on a 2d one, with the Hamiltonians of the list central
    in between. The transport direction is the last lattice vector.

    When the hoppings of the leads reach R cells along it, the junction is
    written in layers of R cells (transporttk/layers.py): its leads Hl and
    Hr are h.get_supercell(R) in 1d and h.get_supercell((1,R)) in 2d, each
    central Hamiltonian is a supercell of a multiple of R cells, and the
    channels, the operators and the DOS of a cell are those of a layer."""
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
        if h1.dimensionality in (1,2): # a chain of layers
            from .layers import principal_layers
            h1,h2 = principal_layers(h1,h2,central,couplings=kwargs)
        if h1.dimensionality==1: # one dimensional
          return create_leads_and_central_list(h2,h1,central,**kwargs) # standard way
        elif h1.dimensionality==2:  # two dimensional
          hout = Heterostructure() # create
          hout.Hr = h2.copy() # store Hamiltonian
          hout.Hl = h1.copy() # store Hamiltonian
          hout.central_hamiltonians = [hc.copy() for hc in central]
          hout.build_kwargs = kwargs # passed on to the 1D junction at each k
          hout.dimensionality = 2 # two dimensional
          hout.has_eh = h1.has_eh # as the slices at each k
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
            from .layers import require_contact_lead
            require_contact_lead(h1,"a 1d lead on a 2d one")
            # the junction of the 1D lead with itself, whose right
            # selfenergy is the one of a site of the 2D lead
            HT = SiteJunction()
            HT.__dict__.update(build(h1,h1,central=central,**kwargs).__dict__)
            HT.Hr = h2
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




class SiteJunction(Heterostructure):
    """The junction of a 1D lead with one cell of a 2D lead, Hl and Hr. Its
    contact is the hopping between two cells of the 1D lead, times the c of
    set_coupling. The last cells of the 1D lead are the central region of
    the formulas, and the 2D lead enters by the selfenergy that its bulk
    Green's function gives through the contact"""
    integrated_lead = True # its selfenergy needs a finite delta
    contact = 1.0 # the c of set_coupling
    # the Green's function of the 2D lead does not depend on c, so the
    # couplings of kappa share it, see kappa._selfenergy_cache_scope
    reuse_selfenergy = False
    _selfenergy_cache = None
    lead_delta = None # the broadening of the 2D lead, None that of the call
    def with_lead_delta(self,delta):
        """A copy whose 2D lead has the broadening delta, which leaves that
        of the 1D lead as it is. Shallow, as with_delta"""
        out = self.with_delta(self.delta)
        out.lead_delta = delta
        return out
    def set_coupling(self,c):
        """Scale the hopping between the two leads by c"""
        self.contact = c
        self.coupling = c
    def get_selfenergy(self,energy,lead=0,nk=40,delta=None,**kwargs):
        """The selfenergy of the 1D lead (lead=0) or of the 2D one
        (lead=1), nk is the first k-mesh of the latter"""
        if lead!=1:
            return super().get_selfenergy(energy,lead=lead,delta=delta,
                                          **kwargs)
        from .. import green
        if self.lead_delta is not None: delta = self.lead_delta
        elif delta is None: delta = self.delta
        delta = delta + self.extra_delta_right
        cache = self._selfenergy_cache if self.reuse_selfenergy else {}
        key = (energy,delta,nk)
        if key not in cache:
            cache[key] = green.bloch_selfenergy(self.Hr,energy=energy,nk=nk,
                             mode="adaptive",delta=delta)[0]
        gf = cache[key]
        gamma = dagger(self.left_inter)*self.contact
        return gamma@gf@dagger(gamma)
    def get_selfenergy_batch(self,energies,**kwargs):
        raise NotImplementedError("the Floquet-Keldysh current is "
                "not implemented for a 1d lead coupled to a 2d one, "
                "so the two leads cannot be both superconducting; "
                "a LocalProbe(h2d,lead=h1d) has it, for a probe on a "
                "site of a 2d system")


# the settings of a junction, set on the object after it is built, that the
# selfenergies and the Green's functions of a 1D junction read
slice_settings = ("delta","scale_lc","scale_rc",
                  "extra_delta_left","extra_delta_right","extra_delta_central",
                  "use_minimal_selfenergy","minimal_selfenergy_gamma",
                  "interpolated_selfenergy","selfgen")


class PreparedSlices():
    """What the k-slices of a 2D junction share at every k, built once:
    for each of the 2D Hamiltonians (left lead, right lead, central ones)
    its prepared chain (htk.kchain.prepare_kchain) and a 1D template,
    h.get_1dh(0.). The slice at k is then a shallow copy of the template
    with the intra and inter of kchain at k, the same matrices
    h.get_1dh(k) gives, without the copy of the whole Hamiltonian that
    get_1dh makes. It holds the matrices of the Hamiltonians, so it is
    valid only while they are not changed: it is built inside one call (a
    didv, a k-map) and dropped after it."""
    def __init__(self,HT):
        from ..htk.kchain import prepare_kchain
        def entry(h):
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


def normal_lead(ht):
    """The index of the normal lead of ht, 0 for the left one and 1 for the
    right one, the left one when both are normal. The choice used to read
    the onsite pairing of the left lead alone, so a lead with its pairing
    on the bonds (px) on the left was taken as the normal one, and the
    conductance of a P-N junction was 6.6e-12 where the N-P one is 4
    (bug_audit_12.md #14)"""
    if not _is_superconducting_lead(ht,"left"): return 0
    if not _is_superconducting_lead(ht,"right"): return 1
    raise ValueError("the normal-lead reflection matrix needs one of the "
            "two leads to be normal, and both of them are superconducting")


def get_reflection_normal_lead(ht,s):
    """The reflection matrix of the normal lead, see normal_lead"""
    i = normal_lead(ht)
    return s[i][i]
