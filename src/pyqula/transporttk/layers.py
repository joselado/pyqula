"""The principal layer of the leads of a junction. The decimation of a lead
and the sweep over the central region take a chain of blocks that couple
only to their neighbors. When a hopping reaches R cells along the
transport direction, which is the last lattice vector, the block is the
layer of R cells, and across that direction the hoppings can have any
range, since they enter as a sum over the transverse momentum. The layer
is another way to write the same crystal, so the conductance is that of
the unit cell."""
import numpy as np
from ..htk.kchain import detect_longest_hopping,nonreciprocity


def lead_range(h):
    """The number of cells that the hoppings of h reach along the
    transport direction, at least 1"""
    return max(1,int(detect_longest_hopping(h,axis=h.dimensionality-1)))


def lead_supercell(h,n):
    """h written in the layer of n cells along the transport direction"""
    if n==1: return h
    from ..htk.supercell import uncut_supercell
    hs = uncut_supercell(h,[1]*(h.dimensionality-1)+[n])
    return hs if h.is_sparse else hs.get_dense()


def repeats_across(h,lead,tol=0.05):
    """Whether the cell of h is a supercell of the one of the lead that does
    not keep its first lattice vector, the one across the junction, up to a
    strain tol. When a1 of h is another vector of the lattice of the lead
    and not a multiple of its a1, h can also be another crystal, as a
    honeycomb cell between triangular leads, and then it does not have the
    sites of a supercell"""
    (a,a0) = [np.array([x.geometry.a1,x.geometry.a2]) for x in (h,lead)]
    m = a@np.linalg.pinv(a0) # the vectors of h in those of the lead
    n = np.round(m)
    if np.max(np.abs(m[0]-n[0]))>tol*np.max(np.abs(m[0])): return False
    if n[0,1]==0.: return bool(abs(n[0,0])>1)
    cells = abs(np.linalg.det(n))
    return bool(np.isclose(cells*lead.intra.shape[0],h.intra.shape[0]))


def principal_layers(left,right,central=[],couplings={}):
    """The two leads written in their common principal layer, the layer of
    the longest range of the two, and the number of cells in it. The central
    Hamiltonians have to be a multiple of it, and the couplings (a dictionary
    of the matrices between the central region and the leads that the caller
    gives, or None) matrices to a layer of the lead."""
    for (name,h) in [("left lead",left),("right lead",right)]+[
            ("central Hamiltonian "+str(i),h) for (i,h) in enumerate(central)]:
        if nonreciprocity(h)>1e-5:
            raise ValueError("the scattering matrix of a junction conserves "
              "the current, so it needs each hopping to be the dagger of "
              "the one in the opposite direction, and in the "+name
              +" one is not")
    n = max(lead_range(left),lead_range(right))
    layer = "h.get_supercell("+("n" if left.dimensionality==1
                                    else "(1,n)")+")"
    for (i,h) in enumerate(central):
        size = h.intra.shape[0]
        if (left.dimensionality==2 and size!=right.intra.shape[0]
                and repeats_across(h,right)):
            # the slices of the layer would be the cells across the junction
            raise ValueError("the central Hamiltonian "+str(i)+" is a "
              "supercell across the junction, its first lattice vector has "
              "length %g and that of the leads %g; repeat it along the "
              "junction only, "%tuple(np.linalg.norm(x.geometry.a1)
              for x in (h,right))+layer)
        if n>1 and size%(n*right.intra.shape[0])!=0:
            raise ValueError("the hoppings of the leads reach "+str(n)
              +" cells along the junction, so the central region is cut in "
              "layers of "+str(n)+" cells of the lead, and the central "
              "Hamiltonian "+str(i)+", of dimension "+str(size)+", is not a "
              "multiple of a layer, of dimension "
              +str(n*right.intra.shape[0])+"; build it as a supercell, "
              +layer+", with n a multiple of "+str(n))
        if lead_range(h)>1:
            raise ValueError("the hoppings of the central Hamiltonian "
              +str(i)+" reach "+str(lead_range(h))+" of its cells, further "
              "than those of the leads; build it as a supercell, "+layer
              +", with n at least that number, and give the leads as "
              "supercells of the same size")
    left,right = lead_supercell(left,n),lead_supercell(right,n)
    # the central Hamiltonian that touches each lead, if there is any
    ends = [h.intra.shape[0] for h in (central[0],central[-1])
            ] if len(central)>0 else [None,None]
    for (name,h,end) in (("left_coupling",left,ends[0]),
                         ("right_coupling",right,ends[1])):
        if couplings.get(name) is None: continue
        shape,m = np.shape(couplings[name]),h.intra.shape[0]
        if len(shape)!=2 or shape[1]!=m or end not in (None,shape[0]):
            raise ValueError(name+" has shape "+str(shape)+", and here it "
              "is a matrix of shape ("+("n" if end is None else str(end))
              +", "+str(m)+"), from the "
              +("other lead" if end is None else "central Hamiltonian next "
              "to the lead")+" to "+("the unit cell" if n==1 else "a layer "
              "of "+str(n)+" cells")+" of the lead, with the spin and "
              "electron-hole components that any Hamiltonian of the "
              "junction has")
    return left,right,n


def require_contact_lead(h,what):
    """Raise if a hopping of the lead h reaches beyond the neighboring
    cell. The lead of `what` touches one site by the hopping between two of
    its cells, and with a longer range that contact is not defined"""
    if lead_range(h)>1:
        raise NotImplementedError(what+" touches one site through the "
            "hopping between two neighboring cells of the lead, so the "
            "lead takes hoppings up to the neighboring cell, and this one "
            "reaches "+str(lead_range(h))+" cells")
