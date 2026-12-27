import numpy as np
from functools import partial
from scipy.sparse import coo_matrix,csc_matrix,issparse


def add_inplane_bfield(h,**kwargs):   add_bfield(h,mode="inplane",**kwargs)
def add_offplane_bfield(h,**kwargs):   add_bfield(h,mode="offplane",**kwargs)

def add_peierls(h,mag_field,**kwargs):
    """Add an out-of-plane field B, in flux quanta per unit area

    mag_field is a number, a uniform field in the gauge of add_bfield, or
    a callable r -> B(r) on a 3D position, a non-uniform field in a gauge
    built here (add_nonuniform_peierls, which takes dr=)"""
    if callable(mag_field):
        extra = [k for k in kwargs if k!="dr"]
        if extra:
            raise TypeError("a non-uniform field builds its own gauge and "
              +"takes only dr=, the spacing of its grid, and got "
              +", ".join(k+"=" for k in extra))
        add_nonuniform_peierls(h,mag_field,**kwargs)
    else:
        if "dr" in kwargs:
            raise TypeError("dr= sets the grid on which a non-uniform field "
              +"is integrated, and the field "+repr(mag_field)+" is a "
              +"number; pass a callable r -> B(r), or drop dr=")
        add_offplane_bfield(h,b=mag_field,**kwargs)



def _orbitals_per_site(h):
    """Number of orbitals per site, and the charge sign of each orbital

    Returns nper and a function giving +1 on an electron orbital and -1 on
    a hole one (+1 everywhere without Nambu), so that the hole block picks
    up the conjugate Peierls phase."""
    # number of orbitals per site: this used to assume 2 for a spinful
    # Hamiltonian, which is wrong for a Nambu one (4 per site) and indexed
    # off the end of the position list
    nsites = len(h.geometry.r) # number of sites
    ndim = h.intra.shape[0] # dimension of the Hamiltonian
    if ndim%nsites!=0:
        raise ValueError("the Hamiltonian dimension "+str(ndim)+" is not a "
          +"multiple of the number of sites "+str(nsites))
    nper = ndim//nsites # orbitals per site
    if h.has_eh: # Nambu Hamiltonian
        # the hole block is -H*(-A), so it must pick up the conjugate
        # Peierls phase; the anomalous block has no single well defined
        # one (a Cooper pair carries charge 2e, and a field there means
        # vortices), so refuse rather than guess
        if not h.get_anomalous_hamiltonian().is_zero():
            raise NotImplementedError("an orbital magnetic field cannot be "
              +"added to a Hamiltonian that already carries a pairing "
              +"amplitude: the anomalous term has no single Peierls phase "
              +"(a Cooper pair has charge 2e, and an orbital field in a "
              +"superconductor means vortices). Add the field to the "
              +"normal-state Hamiltonian first, then turn_nambu()/"
              +"add_swave(), so that the hole block is built from the "
              +"field-carrying electron block")
        # +1 on the electron orbitals of a site, -1 on the hole ones
        ehsign = lambda i: np.where((i%nper)<nper//2,1.0,-1.0)
    else:
        ehsign = lambda i: np.ones(len(i)) # no electron-hole degree of freedom
    return nper,ehsign


def _add_bond_phase(h,bond_phase):
    """Multiply every hopping by exp(i*phase), in place

    bond_phase(ri,rj,d) returns the phase, in radians, of the bonds from
    the sites at rj, in the cell d, to the sites at ri, in the cell 0 (one
    row per bond). It is the phase of the matrix element (i,j) of the
    hopping to the cell d. The storage of every matrix is kept. The
    phase is kept in h, for the operators that are hoppings themselves
    (add_phase_of)."""
    nper,ehsign = _orbitals_per_site(h)
    if not h.is_multicell:
        h.turn_multicell() # turn to multicell form
    g = h.geometry # get geometry
    largest = [0.] # the largest phase of a bond
    def add_phase(m,r1,r2,d): # add the phase
        mo = coo_matrix(m) # convert to coo matrix
        si,sj = mo.row//nper,mo.col//nper # the site of each orbital
        p = bond_phase(r1[si],r2[sj],d)
        largest[0] = max(largest[0],np.max(np.abs(p),initial=0.))
        # the hole block carries the opposite charge, hence the
        # conjugate phase; ehsign is 1 everywhere without Nambu
        data = (mo.data+0.0j)*np.exp(1j*ehsign(mo.row)*p)
        out = csc_matrix((data,(mo.row,mo.col)),shape=mo.shape)
        # keep the storage of the input: a sparse Hamiltonian stays sparse
        if issparse(m): return out
        elif isinstance(m,np.matrix): return out.todense()
        else: return out.toarray()
    # now add the phase to the Hamiltonian
    d0 = np.zeros(3,dtype=int) # the unit cell itself
    h.intra = add_phase(h.intra,g.r,g.r,d0) # add the phase
    for i in range(len(h.hopping)):
        t = h.hopping[i]
        h.hopping[i].m = add_phase(t.m,g.r,g.replicas(d=t.dir),t.dir)
    if largest[0]>1e-10: # there is a field
        # the hopping terms added after this would have no phase
        h.has_orbital_field = True
        h.orbital_phases = h.orbital_phases + [(bond_phase,_cell_of(g))]


def _cell_of(g):
    """The positions of the sites and the lattice vectors, on which a bond
    phase was built"""
    return np.array(list(g.r)+[g.a1,g.a2,g.a3][:g.dimensionality])


def phases_of_a_sum(h1,h2):
    """The bond phases of the sum of two Hamiltonians: those of the one with
    an orbital field, since a term without it (a pairing, a mean field) is
    added to it. Two different fields have no common phase of a bond, and
    the list is empty, which add_phase_of refuses"""
    if not h1.has_orbital_field: return h2.orbital_phases
    if not h2.has_orbital_field: return h1.orbital_phases
    if _same_phases(h1.orbital_phases,h2.orbital_phases):
        return h1.orbital_phases
    return []


def _same_phases(a,b):
    """Whether two bond phases, or two nested sets of them, are the same
    function with the same numbers"""
    if isinstance(a,partial) and isinstance(b,partial):
        return a.func is b.func and _same_phases(a.keywords,b.keywords)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_same_phases(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(map(_same_phases,a,b))
    return np.array_equal(a,b)


def add_phase_of(ho,h):
    """Give the hoppings of ho, an operator on the sites of h, the Peierls
    phases of the orbital fields that h has. An operator that joins two sites
    needs the phase of that bond, otherwise its expectation value changes
    with the gauge of the field"""
    if not h.has_orbital_field: return
    cell = _cell_of(h.geometry)
    if len(h.orbital_phases)==0 or any(c.shape!=cell.shape or
             not np.allclose(c,cell) for (p,c) in h.orbital_phases):
        raise NotImplementedError("an operator that joins two sites needs "
            "the Peierls phase of the orbital field, and it is only known on "
            "the cell on which the field was added, and not for the sum of "
            "two Hamiltonians with different fields. Build the supercell, "
            "the island or the sum first, and add the field after it")
    for (bond_phase,c) in h.orbital_phases: _add_bond_phase(ho,bond_phase)




def add_bfield(h,b=0.0,phi=0.0,mode="inplane",gauge="Landau"):
    """Add a uniform magnetic field b, in flux quanta per unit area, the
    unit of add_peierls.

    The phase of a bond is 2 pi times the line integral of the vector
    potential A along it, and the field is -curl A, the convention of
    add_peierls (d_y A_x - d_x A_y = b for a field along z).

    mode="inplane" is the vector potential A = b z (sin(phi pi),
    -cos(phi pi), 0), so a bond at the height z picks up the phase
    2 pi b z per unit of its length along A, and the field is
    -b (cos(phi pi), sin(phi pi), 0). mode="offplane" is a field b along
    z, in the Landau gauge A = (b y, 0, 0) or the symmetric one
    A = (b y/2, -b x/2, 0). The in-plane mode used to put 2b and the
    out-of-plane mode b/2 (bug_audit_12.md #55)"""
    if h.dimensionality>2:
      raise NotImplementedError("an in-plane magnetic field is only "
              "implemented for Hamiltonians up to 2d")
    cphi = np.cos(phi*np.pi)
    sphi = np.sin(phi*np.pi)
    if mode=="inplane": A = [[0.,0.,sphi],[0.,0.,-cphi],[0.,0.,0.]]
    elif mode=="offplane":
        if gauge=="Landau": A = [[0.,1.,0.],[0.,0.,0.],[0.,0.,0.]]
        elif gauge=="symmetric": A = [[0.,0.5,0.],[-0.5,0.,0.],[0.,0.,0.]]
        else: raise ValueError("unknown gauge '"+str(gauge)
                +"', expected 'Landau' or 'symmetric'")
    else: raise ValueError("unknown mode '"+str(mode)
            +"', expected 'inplane' or 'offplane'")
    bond_phase = partial(_linear_phase,A=b*np.array(A))
    _check_periodic_gauge(h,bond_phase)
    _add_bond_phase(h,bond_phase)
    return h


def _linear_phase(ri,rj,d,A=None):
    """The bond phase of the vector potential A_a(r) = sum_b A[a,b] r_b, the
    same in every cell. Its line integral is the one at the center of the
    bond. The bond phases are functions of this module with their numbers
    bound by partial, so that a Hamiltonian with a field can be saved"""
    r = (ri + rj)/2. # center of each bond
    dr = ri - rj # vector of each bond
    return 2.*np.pi*np.sum((r@A.T)*dr,axis=1)


def _check_periodic_gauge(h,bond_phase,tol=1e-6):
    """Refuse a field whose gauge is not periodic on the lattice of h.

    The Hamiltonian stores the bonds of one cell, and the Bloch sum repeats
    them in every cell with the same phase. The field is then the one asked
    for only if the phase of every bond changes by a multiple of 2 pi when
    the bond is translated by a lattice vector. In the Landau gauge this is
    B (a_i)_y Delta x a whole number for every bond and lattice vector a_i.
    When it fails the Bloch Hamiltonian is not Hermitian, or it is
    Hermitian with the wrong flux through the plaquettes at the boundary
    (future_development/chebyshev_methods.md)"""
    if h.dimensionality==0: return # a finite system has no lattice vectors
    nper = _orbitals_per_site(h)[0]
    g = h.geometry
    vectors = [g.a1,g.a2,g.a3][0:h.dimensionality]
    if not h.is_multicell: h.turn_multicell()
    d0 = np.zeros(3,dtype=int)
    blocks = [(h.intra,g.r,d0)]
    blocks += [(t.m,g.replicas(d=t.dir),t.dir) for t in h.hopping]
    worst = (0.,None) # the largest distance to a whole number of quanta
    for (m,rj,d) in blocks:
        mo = coo_matrix(m)
        keep = np.abs(mo.data)>0.
        si,sj = mo.row[keep]//nper,mo.col[keep]//nper
        if len(si)==0: continue
        ri,rjj = g.r[si],rj[sj]
        p0 = bond_phase(ri,rjj,d)
        for (i,a) in enumerate(vectors):
            dp = (bond_phase(ri+a,rjj+a,d) - p0)/(2.*np.pi) # in flux quanta
            dist = np.abs(dp-np.round(dp))
            if np.max(dist)>worst[0]: worst = (np.max(dist),i)
    if worst[0]>tol:
        i = worst[1]
        raise ValueError("this orbital field is not periodic on the lattice "
          "of the Hamiltonian: translating a bond by the lattice vector a"
          +str(i+1)+" changes its Peierls phase by a fraction of a flux "
          "quantum (off a whole number by "+str(round(worst[0],6))+"), so "
          "the Bloch Hamiltonian would be non-Hermitian or carry the wrong "
          "flux at the cell boundary. In the Landau gauge the field B must "
          "make B (a_i)_y Delta x a whole number for every bond Delta x and "
          "lattice vector a_i. On a 2d cell, h.add_periodic_peierls(nphi) "
          "puts nphi flux quanta through the cell for any integer nphi; or "
          "use a ribbon or a finite island")




def add_periodic_peierls(h,nphi):
    """Add a uniform out-of-plane field of nphi flux quanta through the
    unit cell of a periodic two-dimensional Hamiltonian

    The field is that of add_peierls(nphi/area), in the same direction for
    nphi>0, but in a gauge that is periodic for any integer nphi and any
    pair of lattice vectors. With r = s1 a1 + s2 a2 the fractional
    coordinates in the cell, the phase of the element (i,j) of the hopping
    to the cell (n1,n2) is

        phi_ij = 2 pi N [ s2_c (s1_i - s1_j) + n2 s1_j ]

    with N = nphi times the sign of a1 x a2, s1_i, s1_j, s2_c the
    coordinates of the two ends of the bond and of its center, and the
    site j taken in the cell (n1,n2). The first term is the Landau gauge
    A = 2 pi N s2 grad(s1), uniform in the cell. The second term exists
    only on the bonds that cross the boundary along a2: it is the gauge
    transformation exp(2 pi i N s1) that the translation by a2 carries in
    this gauge (the magnetic translation), so that the Bloch Hamiltonian is
    Hermitian and every plaquette, at the boundary too, has its flux. The
    two magnetic translations commute only for an integer nphi.
    """
    try: is_integer = float(nphi).is_integer()
    except (TypeError,ValueError):
        raise TypeError("the number of flux quanta nphi must be a number, "
          +"and it is "+repr(nphi))
    if not is_integer:
        raise ValueError("a periodic gauge needs an integer number of flux "
          +"quanta through the unit cell, and nphi="+str(nphi)+"; build a "
          +"larger supercell, or use h.add_peierls() on a ribbon or an island")
    if h.dimensionality!=2:
        raise ValueError("a periodic orbital field needs a two-dimensional "
          +"periodic Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality)+"; use h.add_peierls() for an island or a "
          +"ribbon")
    g = h.geometry
    a = np.array([[g.a1[0],g.a2[0]],[g.a1[1],g.a2[1]]]) # columns a1, a2
    omega = np.linalg.det(a) # signed area of the cell, a1 x a2
    if abs(omega)<1e-10:
        raise ValueError("the lattice vectors a1="+str(g.a1)+" and a2="
          +str(g.a2)+" span no area in the xy plane, so there is no flux "
          +"through the cell")
    _add_bond_phase(h,_uniform_periodic_phase(g,nphi))


def _uniform_periodic_phase(g,nphi):
    """The bond phase of add_periodic_peierls(nphi), nphi an integer"""
    a = np.array([[g.a1[0],g.a2[0]],[g.a1[1],g.a2[1]]]) # columns a1, a2
    omega = np.linalg.det(a) # signed area of the cell, a1 x a2
    nflux = int(round(nphi))*np.sign(omega) # same field as add_peierls
    return partial(_periodic_phase,ainv=np.linalg.inv(a),nflux=nflux)


def _periodic_phase(ri,rj,d,ainv=None,nflux=0):
    """The bond phase of add_periodic_peierls, with ainv the matrix that gives
    the fractional coordinates s1, s2"""
    si,sj = ri[:,0:2]@ainv.T,rj[:,0:2]@ainv.T # both ends, j in the cell d
    s2c = (si[:,1] + sj[:,1])/2. # center of the bond
    p = s2c*(si[:,0] - sj[:,0]) + d[1]*sj[:,0] # bulk + boundary
    return 2.*np.pi*nflux*p




def add_nonuniform_peierls(h,bfield,dr=None):
    """Add a non-uniform out-of-plane field B(r), in flux quanta per unit
    area, in a gauge built for it

    bfield is a callable taking a 3D position and returning B there. The
    field is that of the plane z=0, and it acts in the same way on every
    layer (an out-of-plane field that depends only on x and y has no
    divergence). For a constant B it gives the field of add_peierls(B),
    with the same sign.

    We write r = s1 e1 + s2 e2 in a frame of the lattice: e1, e2 = x, y on
    an island, e1 = a1 and e2 the in-plane unit vector normal to it on a
    ribbon, and e1, e2 = a1, a2 on a periodic 2d cell. The flux density in
    these coordinates is b = B det(e1,e2), and the phase of the element
    (i,j) of a hopping is the line integral 2 pi int_j^i (A1 ds1 + A2 ds2)
    of a vector potential with d_s2 A1 - d_s1 A2 = b, the convention of
    add_peierls. On an island and on a ribbon the gauge is

        A1 = int_0^s2 b(s1,s') ds',    A2 = 0,

    periodic along a ribbon when B is periodic along a1. On a 2d cell we
    split b = N + beta(s1) + gamma(s1,s2), with N the flux through the cell
    (which must be an integer), beta the mean of b - N over s2 and gamma
    the rest; N goes through the gauge of add_periodic_peierls, and

        A1 = int_0^s2 gamma(s1,s') ds',    A2 = -int_0^s1 beta(s') ds'

    are periodic in both directions, each shifted to zero mean over the
    cell: a constant vector potential is a shift of k, so in this way the
    bands at a given k do not depend on where the field sits in the cell.
    The integrals are cumulative
    trapezoid sums on a grid of spacing dr (a tenth of the shortest bond by
    default), A is the bilinear interpolation between the nodes, and the
    phase of a bond is its line integral by composite Gauss quadrature. On
    a periodic direction the means are removed on the grid itself, so A is
    exactly periodic and H(k) exactly Hermitian; the flux through a
    plaquette is that of B up to corrections of order dr^2. The field is
    sampled once on each node, so a cell or an island of area S costs
    S/dr^2 calls of bfield.
    """
    if h.dimensionality>2:
        raise NotImplementedError("a non-uniform orbital field is only "
          +"implemented up to 2d, and this Hamiltonian has dimensionality "
          +str(h.dimensionality))
    nper = _orbitals_per_site(h)[0] # also refuses a paired Hamiltonian
    if not h.is_multicell: h.turn_multicell()
    g = h.geometry
    dim = h.dimensionality
    # the frame of the lattice, columns e1 and e2, in the xy plane
    if dim==0: e = np.eye(2)
    elif dim==1:
        e1 = np.array(g.a1[0:2],dtype=float)
        if np.linalg.norm(e1)<1e-10:
            raise ValueError("the lattice vector a1="+str(g.a1)+" has no "
              +"component in the xy plane, so an out-of-plane field has no "
              +"flux between the replicas")
        e = np.array([e1,[-e1[1],e1[0]]/np.linalg.norm(e1)]).T
    else:
        e = np.array([g.a1[0:2],g.a2[0:2]],dtype=float).T
        if abs(np.linalg.det(e))<1e-10:
            raise ValueError("the lattice vectors a1="+str(g.a1)+" and a2="
              +str(g.a2)+" span no area in the xy plane, so there is no "
              +"flux through the cell")
    omega = np.linalg.det(e) # signed, the Jacobian of r(s1,s2)
    einv = np.linalg.inv(e)
    frac = lambda r: np.asarray(r)[:,0:2]@einv.T # coordinates s1, s2
    periodic = [i<dim for i in range(2)] # which directions are periodic
    # the default spacing, a tenth of the shortest bond (in 3D, since an
    # interlayer bond can have a tiny projection on the plane), and the
    # longest extent of a bond along s1 and s2
    blocks = [(h.intra,g.r)] + [(t.m,g.replicas(d=t.dir)) for t in h.hopping]
    lengths,dsmax = [],np.zeros(2)
    for (m,rj) in blocks:
        mo = coo_matrix(m)
        keep = np.abs(mo.data)>0.
        dl = g.r[mo.row[keep]//nper] - rj[mo.col[keep]//nper]
        lengths += list(np.linalg.norm(dl,axis=1))
        dsmax = np.max([dsmax,np.max(np.abs(frac(dl)),axis=0,
                                     initial=0.)],axis=0)
    lengths = np.array(lengths)
    lengths = lengths[lengths>1e-8] # bonds between different sites
    if np.max(dsmax)<1e-12: return # no bond has an in-plane extent
    if dr is None: dr = 0.1*np.min(lengths)
    try: dr = float(dr)
    except (TypeError,ValueError):
        raise TypeError("the grid spacing dr must be a number, and it is "
          +repr(dr))
    if not dr>0.:
        raise ValueError("the grid spacing dr must be positive, and it is "
          +str(dr))
    # the grid: [0,1) on a periodic direction, and on an open one the
    # multiples of the spacing that cover every site and s=0, the origin of
    # the gauge (so that a constant field is exactly add_peierls)
    sr = frac(g.r)
    axes = [] # (first node, spacing, number of intervals) on each axis
    for i in range(2):
        length = np.linalg.norm(e[:,i]) # length of a unit of s_i
        if periodic[i]:
            n = int(np.ceil(length/dr))
            axes.append((0.,1./n,n))
        else:
            hs = dr/length # the spacing in units of s_i
            lo = np.floor(min(np.min(sr[:,i]),0.)/hs)
            hi = np.ceil(max(np.max(sr[:,i]),0.)/hs)
            axes.append((lo*hs,hs,max(int(hi-lo),1)))
    nnodes = np.prod([n + (0 if periodic[i] else 1)
                      for (i,(s0,hs,n)) in enumerate(axes)])
    if nnodes>2e7:
        raise ValueError("the grid of spacing dr="+str(dr)+" has "
          +str(int(nnodes))+" nodes, too many to sample the field on; "
          +"pass a larger dr")
    nodes = [] # coordinates of the nodes on each axis
    for i in range(2):
        (s0,hs,n) = axes[i]
        nn = n if periodic[i] else n+1 # a periodic node is stored once
        nodes.append(s0 + hs*np.arange(nn))
    S1,S2 = np.meshgrid(nodes[0],nodes[1],indexing="ij")
    pts = np.zeros((S1.size,3))
    pts[:,0:2] = np.array([S1.ravel(),S2.ravel()]).T@e.T
    bvals = _evaluate_field(bfield,pts).reshape(S1.shape)
    # the field must have the periodicity of the Hamiltonian
    sample = np.arange(0,len(pts),max(1,len(pts)//200))
    scale = max(np.max(np.abs(bvals)),1e-300)
    for (i,a) in enumerate([g.a1,g.a2][0:dim]):
        shifted = pts[sample].copy()
        shifted[:,0:2] += np.array(a[0:2])
        dif = np.max(np.abs(_evaluate_field(bfield,shifted)
                            - bvals.ravel()[sample]))
        if dif>1e-6*scale:
            raise ValueError("the field is not periodic on the lattice of "
              +"the Hamiltonian: B(r+a"+str(i+1)+") differs from B(r) by "
              +str(dif)+". Build a supercell that holds a period of the "
              +"field, or use a ribbon or a finite island")
    b = bvals*omega # flux density in the coordinates s1, s2
    h1,h2 = axes[0][1],axes[1][1]
    nphi = 0 # flux quanta through the cell that go to the uniform gauge
    if dim==2: # split off the flux through the cell, then beta and gamma
        nphi_cell = np.mean(bvals)*abs(omega) # flux through the cell
        nphi = int(np.round(nphi_cell))
        if abs(nphi_cell-nphi)>1e-2:
            raise ValueError("a periodic 2d cell needs an integer number of "
              +"flux quanta through it, and this field puts "
              +str(nphi_cell)+" (on the grid of spacing dr="+str(dr)+"). "
              +"Build a supercell that holds an integer flux")
        b = b - np.mean(b) # zero mean on the grid, exactly periodic below
        beta = np.mean(b,axis=1) # mean over s2 at each s1
        gamma = b - beta[:,None]
        G = -_cumulative(beta,h1,True) # A2, a function of s1
    else:
        gamma = b
        G = None
    F = _cumulative(gamma,h2,periodic[1],axis=1) # A1 on the nodes
    if not periodic[1]: # put the origin of the gauge at s2=0
        q0 = int(round(-axes[1][0]/h2))
        F = F - F[:,q0][:,None]
    else: # a constant A is a shift of k, so remove the mean of A
        F = F - np.mean(F)
        G = G - np.mean(G)
    # composite rule, four panels per grid cell the longest bond crosses;
    # the same for every block, so that a bond and its Hermitian partner
    # in the opposite cell take the same points
    npan = max(1,int(np.ceil(4*(dsmax[0]/h1 + dsmax[1]/h2))))
    bond_phase = partial(_grid_phase,einv=einv,axes=axes,periodic=periodic,
                         F=F,G=G,npan=npan)
    # the part built here is periodic; the uniform one is periodic up to
    # the magnetic translation, which this check does not know about
    _check_periodic_gauge(h,bond_phase)
    if nphi!=0:
        bond_phase = partial(_sum_of_phases,phases=[bond_phase,
                                          _uniform_periodic_phase(g,nphi)])
    _add_bond_phase(h,bond_phase)


def _sum_of_phases(ri,rj,d,phases=()):
    """The sum of several bond phases"""
    return sum(p(ri,rj,d) for p in phases)


def _grid_phase(ri,rj,d,einv=None,axes=None,periodic=None,F=None,G=None,
                npan=1):
    """The bond phase of add_nonuniform_peierls, the line integral of the
    vector potential whose components are F on the nodes of the grid axes and
    G on those of its first axis (None is zero), in the frame of the lattice,
    of inverse einv, by Gauss quadrature on npan panels per bond"""
    def interp(s,ax): # linear interpolation along one axis
        (s0,hs,n) = axes[ax]
        u = (s - s0)/hs
        i0 = np.floor(u).astype(int)
        if periodic[ax]: return i0%n,(i0+1)%n,u-i0
        i0 = np.clip(i0,0,n-1)
        return i0,i0+1,u-i0
    def potential(s): # A1 and A2 at the points s, one per row
        i0,i1,t = interp(s[:,0],0)
        j0,j1,w = interp(s[:,1],1)
        a1 = ((1-t)*(1-w)*F[i0,j0] + t*(1-w)*F[i1,j0]
              + (1-t)*w*F[i0,j1] + t*w*F[i1,j1])
        if G is None: return a1,0.*a1
        return a1,(1-t)*G[i0] + t*G[i1]
    gx,gw = np.polynomial.legendre.leggauss(3) # nodes on [-1,1]
    si,sj = ri[:,0:2]@einv.T,rj[:,0:2]@einv.T # coordinates s1, s2
    ds = si - sj
    p = np.zeros(len(ds))
    for k in range(npan):
        for (x,wq) in zip(gx,gw):
            tq = (k + (x+1.)/2.)/npan # point along the bond, j to i
            a1,a2 = potential(sj + tq*ds)
            p += wq/(2.*npan)*(a1*ds[:,0] + a2*ds[:,1])
    return 2.*np.pi*p


def _evaluate_field(bfield,pts):
    """The field at each row of pts, as real numbers"""
    out = np.zeros(len(pts))
    for (i,r) in enumerate(pts):
        v = bfield(r)
        try: out[i] = float(np.real_if_close(v))
        except (TypeError,ValueError):
            raise TypeError("the field must return a real number at a "
              +"position, and at "+str(r)+" it returns "+repr(v))
    if not np.all(np.isfinite(out)):
        raise ValueError("the field is not finite at the position "
          +str(pts[np.argmin(np.isfinite(out))]))
    return out


def _cumulative(v,hs,periodic,axis=0):
    """Cumulative trapezoid integral of v along an axis, from the first
    node; on a periodic axis v holds one period and the last node wraps"""
    v = np.moveaxis(np.asarray(v,dtype=float),axis,0)
    if periodic: nxt = np.roll(v,-1,axis=0)[0:len(v)]
    else: nxt = v[1:]
    steps = hs*(v[0:len(nxt)] + nxt)/2.
    out = np.zeros(v.shape)
    out[1:] = np.cumsum(steps,axis=0)[0:len(v)-1]
    return np.moveaxis(out,0,axis)
