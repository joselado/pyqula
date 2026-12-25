import numpy as np
from .check import require_hermitian_term

# routines to apply strain to Hamiltonian

def add_strain(h,sr,**kwargs):
    """Take as input a Hamiltonian, return the Hamiltonian
    with applied strain, every hopping multiplied by a factor. The terms
    between orbitals at the same position (onsite energies, exchange,
    onsite pairing) are not hoppings and stay as they are, so the result
    does not depend on the zero of energy, nor on whether a potential is
    added before or after the strain. In the
    modes "scalar" and "non_uniform" the factor is a function of the
    position, read at the middle of the bond. A bond that leaves the unit
    cell is drawn once towards the cell d and once towards -d, and both
    hoppings take the factor of the drawing towards the forward one
    (htk.g2h.is_forward), so a Hermitian Hamiltonian stays Hermitian"""
    h.turn_multicell() # multicell Hamiltonian
    if not h.has_eh:
      if not h.has_spin: indg = lambda i: i
      elif h.has_spin: indg = lambda i: i//2
      else:
          raise ValueError("cannot map orbital indices onto sites for this "
                  "Hilbert space")
    else: indg = lambda i: i//4 # Nambu, always spinful
    f = strain_mode(sr,**kwargs) # get the function depending on the mode
    def fm(m,r1,r2): # function to modify hopping
        return strain_matrix(m,r1,r2,indg,f)
    hs = h.copy() # h is changed once the result has passed the check
    hs.modify_hamiltonian_matrices(fm,use_geometry=True) # modify matrices
    require_hermitian_term(h,hs.get_dict(),"the strained hopping")
    h.intra,h.hopping = hs.intra,hs.hopping


def strain_mode(sr,mode="scalar"):
    """Create a different function depending on the strain mode"""
    if mode=="scalar": # just change the strength of hoppings
        return lambda r,dr: sr(r)
    elif mode=="directional": # direction-dependent change
        return lambda r,dr: sr(dr)
    elif mode=="non_uniform": # spatial and direction-dependent change
        return lambda r,dr: sr(r,dr)
    else:
        raise ValueError("unknown strain mode; the accepted ones are "
                "'scalar', 'directional' and 'non_uniform'")


def uniaxial_strain(H,d=np.array([1.,0.,0.]),s=0.):
    """Add uniaxial strain"""
    d = np.array(d) ; d = d/np.sqrt(d.dot(d)) # normalize
    def fun(dr): # function to get the strain
        dr = dr/np.sqrt(dr.dot(dr)) # normalize
        dr0 = dr.dot(d) # projection on the direction
        fac = np.abs(dr0) # modulation of the strain
        return 1. + 2*(fac - 0.5)*s # change the hopping
    add_strain(H,fun,mode="directional") # add strain



def strain_matrix(m,rs1,rs2,indg,fs): # function to apply strain to a matrix
    """Apply strain to a matrix, whose columns are at the positions rs1 and
    whose rows are at rs2. An element between two orbitals at the same
    position is not a hopping, and it is left as it is"""
    mo = m.copy() # copy matrix
    from scipy.sparse import coo_matrix,csc_matrix
    mo = coo_matrix(mo) # turn sparse
    for k in range(len(mo.data)):
        ii = indg(mo.col[k])
        jj = indg(mo.row[k])
        r0 = (rs1[ii] + rs2[jj])/2. # average location 
        dr0 = rs1[ii] - rs2[jj] # distance difference
        if dr0.dot(dr0)<1e-4: continue # onsite term
        mo.data[k] = fs(r0,dr0)*mo.data[k]
    from .algebra import issparse
    if issparse(m): return csc_matrix(mo)
    else: return mo.todense()


def graphene_buckling(omega=0.1,dt=0.2,geometry=None):
    """Return the strain function for graphene buckling, to be used with
    mode="non_uniform" in add_strain. Each of the three bonds g_j of the
    honeycomb lattice, of length one, gets the factor 1 + dt*sin(G_j.r),
    with G_j along g_j and |G_j| = 2*omega/sqrt(3). With
    omega = 2*pi/|A1|, where A1 is the lattice vector of a supercell of
    n x n unit cells, the G_j are reciprocal vectors of that supercell, so
    the strain has its period. The pseudomagnetic field, the curl of
    sum_j dt*sin(G_j.r) g_j turned by 90 degrees, is then proportional to
    dt*omega*sum_j cos(G_j.r). omega and dt can be functions of the
    position"""
    if geometry is not None: # get the bond vector from geometry
        r1 = geometry.r[0] # first site
        i2 = geometry.get_connections()[0][0] # one neighbor
        r2 = geometry.r[i2]
        g1 = (r2-r1)[0:2] # vector connecting them
    # now get the three bond vectors
    else:  g1 = np.array([1.,0.]) # make a guess
    #rotation matrix by 120 degrees
    R = np.array([[np.cos(np.pi*2/3.),-np.sin(np.pi*2/3.)],[np.sin(np.pi*2/3.),np.cos(np.pi*2/3.)]])
    g2 = R@g1 # rotate
    g3 = R@g2 # rotate
    def pot(r,dr):
        r = r[0:2]
        dr = dr[0:2]
        if callable(omega): omega0 = omega(r) # callable
        else: omega0 = omega
        if callable(dt): dt0 = dt(r) # callable
        else: dt0 = dt
        omega0 = omega0*2./np.sqrt(3.) # modulus of the wave vectors G_j
        if np.abs(np.abs(dr.dot(g1))-1.0)<1e-3:
            G = g1*omega0 # modulate accordingly
        elif np.abs(np.abs(dr.dot(g2))-1.0)<1e-3:
            G = g2*omega0 # modulate accordingly
        elif np.abs(np.abs(dr.dot(g3))-1.0)<1e-3:
            G = g3*omega0 # modulate accordingly
        else:
            print("Unrecognized direction",dr,"returning 1")
            return 1.
        return 1. + dt0*np.sin(G.dot(r))
    return pot # return potential
