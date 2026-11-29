import numpy as np
from scipy.sparse import coo_matrix,csc_matrix,issparse


def add_inplane_bfield(h,**kwargs):   add_bfield(h,mode="inplane",**kwargs)
def add_offplane_bfield(h,**kwargs):   add_bfield(h,mode="offplane",**kwargs)

def add_peierls(h,mag_field,**kwargs):
    add_offplane_bfield(h,b=mag_field*2,**kwargs)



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
    hopping to the cell d. The storage of every matrix is kept."""
    nper,ehsign = _orbitals_per_site(h)
    if not h.is_multicell:
        h.turn_multicell() # turn to multicell form
    g = h.geometry # get geometry
    def add_phase(m,r1,r2,d): # add the phase
        mo = coo_matrix(m) # convert to coo matrix
        si,sj = mo.row//nper,mo.col//nper # the site of each orbital
        p = bond_phase(r1[si],r2[sj],d)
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




def add_bfield(h,b=0.0,phi=0.0,mode="inplane",gauge="Landau"):
    """Add an in-plane magnetic field"""
    if h.dimensionality>2:
      raise NotImplementedError("an in-plane magnetic field is only "
              "implemented for Hamiltonians up to 2d")
    cphi = np.cos(phi*np.pi)
    sphi = np.sin(phi*np.pi)
    def get_phase(r,dr): # r and dr have one row per bond
        if mode=="inplane": return 2*r[:,2]*(dr[:,0]*sphi - dr[:,1]*cphi)
        elif mode=="offplane":
            if gauge=="Landau": return r[:,1]*dr[:,0]/2.
            elif gauge=="symmetric":
                return r[:,1]*dr[:,0]/4.- r[:,0]*dr[:,1]/4.
            else: raise ValueError("unknown gauge '"+str(gauge)
                    +"', expected 'Landau' or 'symmetric'")
        else: raise ValueError("unknown mode '"+str(mode)
                +"', expected 'inplane' or 'offplane'")
    def bond_phase(ri,rj,d): # same phase in every cell
        r = (ri + rj)/2. # center of each bond
        dr = ri - rj # vector of each bond
        return b*get_phase(r,dr)*2.*np.pi
    _check_periodic_gauge(h,bond_phase)
    _add_bond_phase(h,bond_phase)
    return h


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
    nflux = int(round(nphi))*np.sign(omega) # same field as add_peierls
    ainv = np.linalg.inv(a)
    frac = lambda r: r[:,0:2]@ainv.T # fractional coordinates s1, s2
    def bond_phase(ri,rj,d):
        si,sj = frac(ri),frac(rj) # both ends, j in the cell d
        s2c = (si[:,1] + sj[:,1])/2. # center of the bond
        p = s2c*(si[:,0] - sj[:,0]) + d[1]*sj[:,0] # bulk + boundary
        return 2.*np.pi*nflux*p
    _add_bond_phase(h,bond_phase)
