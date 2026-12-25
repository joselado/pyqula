import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.spatial import cKDTree
from ..hamiltonians import Hamiltonian
from ..htk import fusion
from .fillingmesh import filling_mesh


class HeavyFermionHamiltonian(Hamiltonian):
    """The Hamiltonian that H2HFH returns, with conduction sites below z=0
    and localized sites above it"""

    def add_kondo(self,JK):
        """Add, in place, the hybridization JK, a number or a function of
        the position, between the two sites of every pair"""
        add_kondo(self,JK)

    def get_supercell(self,nsuper,**kwargs):
        """The supercell, as Hamiltonian.get_supercell, with every unit cell
        of a three-dimensional lattice in one piece. A supercell matrix
        takes the sites inside a box, and the box can hold a conduction site
        and the localized site on top of it from different cells of the
        supercell, where their heights no longer tell which one is
        localized"""
        from ..kondolattice import shift_sites, split_cells
        from ..unfolding import get_supercell_map
        hs = super().get_supercell(nsuper,**kwargs)
        if self.dimensionality<3 or np.ndim(nsuper)!=2: return hs
        M,R,primal = get_supercell_map(hs.geometry,self.geometry)
        D = split_cells(M,R)[0] # the cell of the supercell each site is in
        if np.any(D): shift_sites(hs,-D,M,R)
        return hs


def H2HFH(h,JK=0.0,J=0.):
    """The Hamiltonian of a lattice h whose unit cell is flat, with its
    sites at one height z, with a localized site on top of every one of its
    sites, coupled to it with the hybridization JK, a number or a function
    of the position of the site, and with a hopping J between
    first-neighbor localized sites, which are half filled for JK=0 (their
    level is off by less than 0.01J on the triangular lattice, from the
    k-mesh of the count). Several orbitals of h at one position have one
    localized site each, and both JK and J join only equal orbitals, the
    n-th site at a position with the n-th one. The lattice vectors can have
    a z component, as in a cubic crystal. The cell is put at z=0, with its
    sites at z=-0.5 and the localized ones at z=0.5, and h.add_kondo and
    the operators "kondo_sites" and "dispersive_electrons" read that height
    (see require_two_layers)"""
    if h.has_eh:
        raise NotImplementedError("the heavy-fermion Hamiltonian is not "
                "implemented with superconductivity")
    if h.has_kondo:
        raise ValueError("this Hamiltonian already has Kondo sites")
    width = np.max(h.geometry.r[:,2]) - np.min(h.geometry.r[:,2])
    if width>1e-4:
        raise NotImplementedError("the heavy-fermion Hamiltonian is only "
                "implemented for a unit cell with all its sites at the same "
                "height z, and those of this one span "+str(width))
    h = h.get_dense() # a new Hamiltonian, the one of the caller stays
    h.turn_spinful()
    g = h.geometry.copy() ; g.r[:,2] -= np.mean(g.r[:,2]) # cell at z=0
    gl = g.copy() ; gl.r[:,2] += 0.5 ; gl.r2xyz()
    hl = gl.get_hamiltonian(has_spin=False,tij = [J])
    keep_same_orbital(hl)
    hl.set_filling(0.5,nk=filling_mesh(gl)) # set to half filling
    hl.turn_spinful()
    # Hamiltonian of the extended modes
    gd = g.copy() ; gd.r[:,2] -= 0.5 ; gd.r2xyz()
    h.geometry = gd
    hd = h.copy() 
    # now the interlayer coupling
    hf = fusion.hamiltonian_fusion(hd,hl)
    h = HeavyFermionHamiltonian(hf.geometry)
    vars(h).update(vars(hf))
    h.has_kondo = True # now with Kondo sites
    if JK!=0.: add_kondo(h,JK) # add Kondo coupling
    return h


def require_two_layers(h):
    """Refuse a cell that is not one layer of conduction sites below z=0 and
    one of localized sites above it, as a supercell along z, or a supercell
    of a lattice left with one of the two kinds of sites, whose cell is
    centered at z=0. There the sign of z does not identify the localized
    sites"""
    z = h.geometry.r[:,2]
    layers = [zi for zi in (z[z>0.],z[z<=0.]) if len(zi)>0]
    if np.min(np.abs(z))>1e-4 and all(np.ptp(zi)<1e-4 for zi in layers):
        return
    raise NotImplementedError("the localized sites of a heavy-fermion "
            "Hamiltonian are identified by their height, so its cell can "
            "hold only one layer of conduction sites, below z=0, and one of "
            "localized sites, above it; this cell has sites at z="
            +str(np.unique(np.round(z,4)).tolist()))


def keep_same_orbital(h):
    """Remove, in place, the hoppings of h between different orbitals. Several
    orbitals at one position are several sites, and the n-th site at a
    position, up to a lattice vector, is taken as the orbital n"""
    g = h.geometry
    A = np.array([g.a1,g.a2,g.a3])[:g.dimensionality]
    r = g.r - np.floor(g.r@np.linalg.pinv(A) + 1e-4)@A # in one cell
    pairs = cKDTree(r).query_pairs(1e-2,output_type="ndarray") # i<j
    if len(pairs)==0: return # one orbital per position
    n = np.bincount(pairs[:,1],minlength=len(r)) # the orbital of each site
    ns = h.intra.shape[0]//len(r) # entries per site, two with spin
    def same(m):
        m = coo_matrix(m)
        keep = n[m.row//ns]==n[m.col//ns]
        m = csc_matrix((m.data[keep],(m.row[keep],m.col[keep])),shape=m.shape)
        return m if h.is_sparse else m.toarray()
    h.intra = same(h.intra)
    if h.is_multicell:
        for t in h.hopping: t.m = same(t.m)


def add_kondo(self,JK):
    """Add the Kondo coupling JK between the two sites of every pair"""
    from ..specialhopping import obj2callable
    JKf = obj2callable(JK) # so that it is callable
    require_two_layers(self)
    def ft(r1,r2):
        if r1[2]*r2[2]<0.: # different layers
            dr = r1-r2
            rm = (r1+r2)/2. # average position
            dr2 = dr.dot(dr)
            if 0.9<dr2<1.1: return JKf(rm)
        return 0.
    gt = self.geometry.copy()
    gt.dimensionality = 0 # the two sites of a pair are in the same cell
    ht = gt.get_hamiltonian(has_spin=True,tij=ft)
    keep_same_orbital(ht) # each orbital has its own localized site
    self.add_hamiltonian(ht) # include this contribution


def get_operator(self,name,**kwargs):
    """Return operators for systems with Kondo sites"""
    if name not in ("kondo_sites","dispersive_electrons"):
        raise ValueError("unknown operator for a Kondo Hamiltonian; the "
                "accepted ones are 'kondo_sites' and 'dispersive_electrons'")
    require_two_layers(self)
    if name=="kondo_sites": return self.get_operator(lambda r: 1.*(r[2]>0.))
    return self.get_operator(lambda r: 1.*(r[2]<0.))
