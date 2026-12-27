# routines to work with wannier hamiltonians
from __future__ import print_function
import numpy as np
from . import hamiltonians
from . import geometry
from scipy.sparse import csc_matrix as csc
from scipy.sparse import bmat
from scipy.sparse import coo_matrix
from . import multicell
from . import angular
import scipy.linalg as lg
import os
import re
from .check import require_spin


_BOHR = 0.529177210903 # in Angstrom

_without_win = ("; read_multicell_hamiltonian reads by default the hoppings "
        "alone, without this file, on a dummy geometry")


def read_unit_cell(input_file="wannier.win"):
  """The three lattice vectors of the unit_cell_cart block, in Angstrom.
  The first line of the block can be the unit, ang or bohr, and without it
  the unit is the Angstrom, as in Wannier90"""
  ll = read_between("begin unit_cell_cart","end unit_cell_cart",input_file)
  unit = 1.
  if len(ll)>0 and ll[0][0].isalpha(): # a line with the unit
    name = ll.pop(0).lower()
    if name.startswith("bohr"): unit = _BOHR
    elif not name.startswith("ang"):
      raise ValueError("the unit of the unit_cell_cart block of "
              +str(input_file)+" must be ang or bohr, and it is "+name)
  if len(ll)!=3:
    raise ValueError(str(input_file)+" must have a unit_cell_cart block "
            "with the three lattice vectors, and "+str(len(ll))
            +" were found"+_without_win)
  return [unit*np.array([float(x) for x in l.split()[0:3]]) for l in ll]


def read_geometry(input_file="wannier.win",dim=2):
  """Reads the geometry of the wannier calculation, one site for each
  projection of the file, with the lengths in Angstrom. The positions of the
  atoms are read from the atoms_frac block. dim is the number of lattice
  vectors along which the crystal is periodic"""
  a1,a2,a3 = read_unit_cell(input_file)
  if len(read_between("begin atoms_cart","end atoms_cart",input_file))>0:
    raise ValueError("the positions of the atoms of "+str(input_file)
            +" are in an atoms_cart block, and only atoms_frac, the "
            "positions in units of the lattice vectors, is read"+_without_win)
  g = geometry.Geometry()
  g.dimensionality = dim
  g.has_spin = False
  g.has_sublattice = False
  g.a1 = a1  # store vector
  g.a2 = a2  # store vector
  g.a3 = a3  # store vector
  # read the coordinates 
  ll = read_between("begin projections","end projections",input_file)
  rs = [] # empty list for positions
  g.atoms_have_names = True # Atoms have names
  g.atoms_names = [] # initalize
  for l in ll:
    name = l.split(":")[0] # get name of the atom
    r = get_positions(name,input_file) # get positins of the atoms
    g.atoms_names += [name]*len(r) # append this names
    for i in range(len(r)): # to real coordinates
      r[i] = r[i][0]*a1 + r[i][1]*a2 + r[i][2]*a3
    rs += r # store positions
  if len(rs)==0:
    raise ValueError("no projection of "+str(input_file)+" names an atom of "
            "its atoms_frac block, so the orbitals have no position"
            +_without_win)
  g.r = np.array(rs) # store in the class
  g.r2xyz() # store also in xyz atributes
  g.get_fractional() # fractional coordinates
  return g


def read_spinors(input_file="wannier.win"):
  """Whether the calculation of wannier.win has spinor Wannier functions, the
  keyword spinors of Wannier90, false when it is not in the file"""
  with open(input_file) as f:
    for l in f:
      l = re.split("[!#]",l)[0] # without the comment
      m = re.match(r"\s*spinors\s*[=:\s]\s*\.?([tf])",l,re.IGNORECASE)
      if m is not None: return m.group(1).lower()=="t"
  return False


def dummy_geometry(H,dim=2):
    """Return a dummy geometry for this Hamiltonian, with one site per
    orbital, of both spins if it is spinful: a chain, a square lattice or a
    cubic lattice for dim 1, 2 and 3"""
    from . import geometry
    n = H.intra.shape[0]//(2 if H.has_spin else 1)
    if dim==1: return geometry.chain().get_supercell(n)
    if dim==3: return geometry.cubic_lattice().get_supercell((n,1,1))
    return geometry.square_lattice().get_supercell((n,1))



def get_positions(atom,input_file):
  """Get positions of certain orbitals"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  rs = [] # empty list
  for l in ll: # loop over lines
    l = l.split()
    name = l[0]
    if atom==name: # found atom
      r = np.array([float(l[1]),float(l[2]),float(l[3])]) # position
      rs.append(r) # add to the list
  return rs # return positions


def get_orbitals(specie,input_file="wannier.win"):
  """ Get the names of the orbitals of a cetain atom"""
  lorb = read_between("begin projections","end projections",input_file)
  orbs = []
  for l in lorb: # loop over orbitals
    sname = l.split(":")[0] # name of the atom
    oname = l.split(":")[1] # name of the orbital
    oname = oname.split()[0] # remove the \n
    if specie==sname: orbs.append(oname)
  return orbs

def get_all_orbitals(input_file="wannier.win"):
  """Get the names of all the orbitals, in the order of the rows of the
  Hamiltonian: the projections as they are written in the file, and for each
  one the atoms of its specie"""
  nout = []
  for l in read_between("begin projections","end projections",input_file):
    if ":" not in l: continue # not a projection
    a,io = l.split(":")[0:2] # name of the atom and of the orbital
    io = io.split()[0] # remove the \n
    nat = get_atoms_specie(a,input_file=input_file) # number of atoms
    nout += [a+str(i)+"," + io for i in range(nat)]
  return nout


def get_atoms_specie(specie,input_file="wannier.win"):
  """ Get number of atoms o a certain specie"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  nat = 0
  for l in ll:
    name = l.split()[0] # name of the atom
    if name==specie: nat +=1 
  return nat # return umber of atoms






def get_index_orbital(specie,atom,orbital,input_file="wannier.win"):
  """Get the index of a certain orbital"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  lorb = read_between("begin projections","end projections",input_file)
  iorb = 0 # index in the matrix
  print(specie)
  for l in lorb: # loop over orbitals
    sname = l.split(":")[0] # name of the atom
    oname = l.split(":")[1] # name of the orbital
    oname = oname.split()[0] # remove the \n
    ifound = 0 # number of atoms found
    for la in ll: # loop over atoms in the structure
      rname = la.split()[0] # name of the atom in the structure
      if rname==sname: 
        iorb += 1 # increase de counter of the hamiltonian index 
        ifound += 1 # increase the counter in the atoms
      # if the desired orbital and atom has been reached
      if specie==sname and atom==ifound and orbital==oname:
        return iorb
  raise ValueError("orbital not found in the wannier input file for the "
          "requested specie and atom")



def read_between(a,b,input_file):
  """The lines between the ones that contain a and b (in lower case, the
  file in any case), without the empty lines and the comments"""
  out = []
  start = False # found the first line
  with open(input_file) as f:
    for l in f:
      l = l.split("!")[0].split("#")[0].strip() # without the comment
      if l=="": continue
      key = " ".join(l.lower().split())
      if b in key: break # end of the block
      if start: out.append(l) # store line
      if a in key: start = True # found beginning
  return out # return output lines





def read_hamiltonian(input_file="hr_truncated.dat",is_real=False,
        has_spin=None):
    """Reads a 2d Hamiltonian from a file with one hopping per line, n1 n2 n3
    i j Re Im: the cell, the two orbitals and the element of the matrix. This
    is the list of hoppings of seedname_hr.dat of Wannier90, without its
    header and with every hopping already divided by the degeneracy of its
    cell. Every hopping is kept: with couplings up to the first neighboring
    cells the result has the matrices h.tx, h.ty, h.txy and h.txmy, and with
    longer ones it is a multicell Hamiltonian. The positions and the names of
    the orbitals are read from wannier.win if this file is there, see
    read_geometry, and its number of orbitals has to be the one of the
    Hamiltonian. Without the file the orbitals are on a dummy geometry.
    has_spin is the one of read_multicell_hamiltonian, read by default from
    wannier.win"""
    if has_spin is None and os.path.isfile("wannier.win"):
        has_spin = read_spinors()
    h = read_multicell_hamiltonian(input_file=input_file,is_real=is_real,
            has_spin=has_spin)
    if any(t.dir[2]!=0 and np.any(t.m) for t in h.hopping):
        raise ValueError("read_hamiltonian reads a 2d Hamiltonian, and "
                +str(input_file)+" has hoppings along the third lattice "
                "vector; use read_multicell_hamiltonian with dim=3")
    if all(np.max(np.abs(t.dir))<=1 for t in h.hopping if np.any(t.m)):
        h.hopping = [t for t in h.hopping if np.any(t.m)]
        h = multicell.turn_no_multicell(h)
    try: g = read_geometry() # read the geometry of the system
    except FileNotFoundError: return h # dummy geometry
    check_number_of_orbitals(h,g)
    h.geometry = g
    h.orbitals = get_all_orbitals()
    return h


def check_number_of_orbitals(h,g):
    """Raise unless the geometry read from wannier.win has one site per
    orbital of the Hamiltonian"""
    norb = len(h.intra)//(2 if h.has_spin else 1) # of one spin
    if len(g.r)!=norb:
        raise ValueError("the geometry read from wannier.win has "
              +str(len(g.r))+" sites and the Hamiltonian read from "
              +"the hr file has "+str(norb)+" orbitals"
              +(" per spin" if h.has_spin else "; for a calculation with "
              "spinors give has_spin=True"))



def read_multicell_hamiltonian(input_file="hr_truncated.dat",
                                ncells=None,win_file="wannier.win",
                                dim=2,skip_win=True,path=None,
                                nmax=None,is_real=False,has_spin=None):
    """Reads a Hamiltonian from a file of hoppings, in the format of
    read_hamiltonian. The result has all of them, or
    with those up to ncells=[n1,n2,n3] cells away (nmax for the three). With
    is_real the file has no column with the imaginary part. dim is the number
    of lattice vectors along which the system is periodic. The orbitals are on
    a dummy geometry, one site each, and skip_win=False reads their positions
    from win_file, see read_geometry.

    has_spin=True is for a calculation with spinors, whose file does not say
    it. The two spins of an orbital are then next to each other, up and down,
    as Wannier90 writes them, and a file with all the up orbitals first has to
    be reordered before. Read as spinless, a system with time reversal has the
    Chern number as its invariant, which is zero, and not the Z2 one. None (the
    default) takes the keyword spinors of win_file with skip_win=False, and
    False with no such file"""
    if path is not None: 
        inipath = os.getcwd() # current path
        os.chdir(path) # go there
    mt = np.genfromtxt(input_file) # get file
    m = mt.transpose() # transpose matrix
    if ncells is None: # use all the hoppings
        if nmax is None: 
            nmax = int(np.max(np.abs(m[0:3])))
        ncells = [nmax,nmax,nmax]
    # read the hamiltonian matrices, a dictionary {cell: matrix}
    norb = int(np.max(np.abs(m[3:5]))) # number of orbitals
    if has_spin is None: # from wannier.win, if it is read
        has_spin = not skip_win and read_spinors(win_file)
    if has_spin and norb%2!=0:
        raise ValueError("a spinful Hamiltonian has two rows per orbital, and "
                +str(input_file)+" has "+str(norb)+" rows, an odd number")
    matrices = {(0,0,0):np.zeros((norb,norb),dtype=np.complex128)}
    for l in mt: # look into the file
      d = tuple(int(x) for x in l[0:3]) # cell
      if d not in matrices:
        matrices[d] = np.zeros((norb,norb),dtype=np.complex128)
      t = l[5] if is_real else l[5] + 1j*l[6]
      matrices[d][int(l[3])-1,int(l[4])-1] = t # store element
    tlist = [] # list of hoppings
    for d in sorted(matrices): # loop over cells
      if d==(0,0,0): continue # skip intracell
      if any(abs(x)>n for (x,n) in zip(d,ncells)): continue # not asked for
      tlist.append(multicell.Hopping(d=d,m=matrices[d])) # store hopping
    g = geometry.kagome_lattice() # create geometry
    h = g.get_hamiltonian() # build hamiltonian
    h.is_multicell = True
    if not skip_win: # do not skip wannier.win
      h.orbitals = get_all_orbitals(input_file=win_file)
    h.hopping = tlist # list of hoppings
    h.has_spin = has_spin
    h.matrix_error = 1e-6 # the file has six decimals
    h.intra = matrices[(0,0,0)]
    if not skip_win: # do not skip readin wannier.win
        h.geometry = read_geometry(input_file=win_file,dim=dim)
        h.geometry.center() # center the geometry
        check_number_of_orbitals(h,h.geometry)
    else: 
        h.geometry = dummy_geometry(h,dim=dim) # dummy geometry
    h.dimensionality = dim
    h.geometry.dimensionality = dim
    if path is not None: 
        os.chdir(inipath) # go back
        h.wannierpath = path # store
    else: h.wannierpath = None
    # now lets add the SOC method
    def get_soc(self,name,soc):
        require_spin(self,"the spin-orbit coupling")
        if self.has_eh:
            raise NotImplementedError("get_soc is not implemented for "
                "Hamiltonians with the electron-hole (Nambu) degree of freedom; "
                "call it before h.setup_nambu_spinor()")
        m = generate_soc(name,soc,path=self.wannierpath) # of one unit cell
        ncells = self.intra.shape[0]//m.shape[0] # more than one in a supercell
        self.intra = self.intra + np.kron(np.identity(ncells),m)
    import types
    h.get_soc = types.MethodType(get_soc,h) # add the method
    return h







def get_klist(input_file="wannier.win",nkpoints=500):
  """ Get the klist for bands calculation"""
  ll = read_between("begin kpoint_path","end kpoint_path",input_file)
  kp = [] # empty vertex
  for l in ll: 
    l2 = l.split() # split the numbers
    kp.append([[float(l2[1]),float(l2[2]),float(l2[3])],[float(l2[5]),float(l2[6]),float(l2[7])]])
  klist = [] # empty klist
  nk = int(nkpoints/len(kp)) # number of kpoints
  for (k1,k2) in kp: # loop over pairs
    k1 = np.array(k1)
    k2 = np.array(k2)
    dk = (k2-k1)/nk # create dk
    for i in range(nk): # loop over ks
      klist.append(k1+i*dk)
  return klist


def get_num_wannier(input_file):
  """Get the number of wannier orbitals"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  lorb = read_between("begin projections","end projections",input_file)
  norb = 0
  for o in lorb: # loop over orbitals
    name = o.split(":")[0] # name of the orbital
    for l in ll:
      rname = l.split()[0] # name of the atom
      if name==rname: norb += 1
  return norb # return number of orbitals




def write_wannier_names(input_file="wannier.win",output_file="ORBITALS.OUT"):
  """Get the number of wannier orbitals"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  lorb = read_between("begin projections","end projections",input_file)
  norb = 0
  fo = open(output_file,"w") # open file to write
  fo.write("# Name of the atom,    index of this type of atom, name of the orbital\n")
  for o in lorb: # loop over orbitals
    iatom = 1 # initialize
    name = o.split(":")[0] # name of the orbital
    oname = o.split(":")[1] # name of the orbital
    oname = oname.split()[0]
    for l in ll:
      rname = l.split()[0] # name of the atom
      if name==rname: # if this atom found
        fo.write(name + "              " +str(iatom)+"               "+oname+"\n") # new line
        iatom += 1 # increase atom counter
  fo.close()
  print("Orbitals written to",output_file)









def get_num_atoms(specie,input_file):
  """Get the number of wannier orbitals"""
  ll = read_between("begin atoms_frac","end atoms_frac",input_file)
  nat = 0 # initialize
  for l in ll:
    name = l.split()[0] # name of the atom
    if name==specie: nat += 1
  return nat # return number of orbitals






def generate_soc(specie,value,input_file="wannier.win",nsuper=1,path=None):
  """Add SOC to a hamiltonian based on wannier.win"""
  if path is not None: 
      inipath = os.getcwd() # current path
      os.chdir(path) # go there
  o = open(".soc.status","w")
  iat = 1 # atom counter
  orbnames = names_soc_orbitals(specie) # get which are the orbitals
  ls = soc_l((len(orbnames)-1)/2) # get the SOC matrix
  norb = get_num_wannier(input_file) # number of wannier orbitals
  m = np.array([[0.0j for i in range(norb*2)] for j in range(norb*2)]) # matrix
  nat = get_num_atoms(specie,input_file) # number of atoms of this specie
  for iat in range(nat):
   # try:
#      fo.write("Attempting "+specie+"  "+str(iat+1)+"\n")
      for i in range(len(orbnames)): # loop over one index
        orbi = orbnames[i] 
        for j in range(len(orbnames)): # loop over other index
          orbj = orbnames[j]
          ii = get_index_orbital(specie,iat+1,orbi,input_file)  # index in wannier
          jj = get_index_orbital(specie,iat+1,orbj,input_file) # index in wannier
#          fo.write(str(ii)+"   "+str(jj)+"\n")
          ii += -1 # python starts in 0
          jj += -1 # python starts in 0
          m[2*ii,2*jj] = ls[2*i,2*j] # store the soc coupling
          m[2*ii+1,2*jj] = ls[2*i+1,2*j] # store the soc coupling
          m[2*ii,2*jj+1] = ls[2*i,2*j+1] # store the soc coupling
          m[2*ii+1,2*jj+1] = ls[2*i+1,2*j+1] # store the soc coupling
   #   return
   # except: break
#  fo.close()
  n = nsuper**2 # supercell
  mo = [[None for i in range(n)] for j in range(n)]
  for i in range(n): mo[i][i] = csc(m) # diagonal elements
  mo = bmat(mo).todense() # dense matrix
  if path is not None: 
      os.chdir(inipath) # go there
      print(np.max(np.abs(mo)))
  return np.array(mo*value) # return matrix
#  for name in atoms: # loop over atoms



def names_soc_orbitals(specie):
  return angular.names_soc_orbitals(specie)




def ylm2xyz_l2(has_spin=True):
  """Return the matrix that converts the cartesian into spherical harmonics"""
  m = angular.ylm2xyz_l2() # return change of bassi matrix
  if has_spin:
    from .increase_hilbert import spinful
    m = spinful(m) # with spin degree of freedom
  return m



def ylm2xyz_l1(has_spin=True):
  """Return the matrix that converts the cartesian into spherical harmonics"""
  m = angular.ylm2xyz_l1() # return change of bassi matrix
  if has_spin:
    from .increase_hilbert import spinful
    m = spinful(m) # with spin degree of freedom
  return m







def soc_l(l):
  """Calculate the spin orbit coupling in a basis of spherical harmonics"""
  l = int(l)
  nm = 2*l + 1 # number of components
  zero = np.array([[0.0j for i in range(2*nm)] for j in range(2*nm)])
  # initialize matrices
  lz = zero.copy()
  lx = zero.copy()
  ly = zero.copy()
  lm = zero.copy()
  lp = zero.copy()
  # create l+ and l- and lz
  for m in range(-l,l): # loop over m components
    val = np.sqrt((l-m)*(l+m+1)) # value of the cupling
    im = m + l
    lp[2*(im+1),2*im] = val # up channel
    lp[2*(im+1)+1,2*im+1] = val # down channel
  for m in range(-l,l+1): # loop over m components
    im = m + l
    lz[2*im,2*im] = m # value of lz, up channel
    lz[2*im+1,2*im+1] = m # value of lz, down channel
  lm = lp.conj().T # adjoint
  lx = (lp + lm) /2.
  ly = -1j*(lp - lm) /2.
  # create spin matrices
  sz = zero.copy()
  sx = zero.copy()
  sy = zero.copy()
  for m in range(-l,l+1): # loop over m components
    im = m + l
    sx[2*im,2*im+1] = 1.0 
    sx[2*im+1,2*im] = 1.0 
    sy[2*im,2*im+1] = -1j 
    sy[2*im+1,2*im] = 1j 
    sz[2*im,2*im] = 1.
    sz[2*im+1,2*im+1] = -1.
  # check that the matrix is fine
  sx = sx/2.
  sy = sy/2.
  sz = sz/2.
  if True:
    comm_zero(sx,lx)
    comm_zero(sx,ly)
    comm_zero(sx,lz)
    comm_zero(sy,ly)
    comm_zero(sz,lz)
    comm_angular(sx,sy,sz)
    comm_angular(sy,sz,sx)
    comm_angular(sz,sx,sy)
    comm_angular(lx,ly,lz)
    comm_angular(ly,lz,lx)
    comm_angular(lz,lx,ly)
  ls = lx@sx + ly@sy + lz@sz  # SOC matrix
  import scipy.linalg as lg
  from scipy.sparse import csc_matrix as csc
  if l==2: R = ylm2xyz_l2() # get change of basis matrix
  if l==1: R = ylm2xyz_l1() # get change of basis matrix
  ls = R.conj().T @ ls @ R # change to cartesian orbitals
  return ls # return the matrix



def comm_angular(x,y,z):
  from scipy.sparse import csc_matrix as csc
  xy = x@y - y@x
  xy = xy - 1j*z
  if np.abs(np.max(xy))>0.001:
    raise ValueError("the angular momentum matrices do not satisfy the "
            "expected commutation relation")



def comm_zero(x,y):
  xy = x@y - y@x
  if np.abs(np.max(xy))>0.01:
    raise ValueError("the two matrices are expected to commute, and they do "
            "not")



def symmetrize_atoms(h,specie,input_file="wannier.win"):
  """Give, in place, the same onsite term to every atom of a specie: for
  each of its orbitals, the average over the atoms. In a spinful
  Hamiltonian the onsite term of an orbital is its 2x2 matrix in spin, the
  energy and the exchange field e + m.sigma, and the whole matrix is
  averaged, so the result does not depend on the spin axes. The average
  exchange field of an antiferromagnet, whose atoms are not equivalent, is
  zero. The elements between different orbitals, the spin-orbit coupling
  of an atom included, are left as they are"""
  if h.has_eh:
    raise NotImplementedError("symmetrize_atoms is not implemented for "
            "Hamiltonians with the electron-hole (Nambu) degree of freedom; "
            "call it before h.setup_nambu_spinor()")
  orbs = get_orbitals(specie,input_file=input_file) # read the orbitals
  nat = get_atoms_specie(specie,input_file=input_file) # number of atoms
  ns = 2 if h.has_spin else 1 # spin components of an orbital
  for iorb in orbs: # loop over orbitals
    blocks = [] # the orbital in each atom
    for iat in range(nat): # loop over atoms
      i = get_index_orbital(specie,iat+1,iorb,input_file=input_file) - 1
      blocks.append(slice(ns*i,ns*(i+1)))
    avg = sum(h.intra[b,b] for b in blocks)/nat # average value
    for b in blocks: h.intra[b,b] = avg # substitute by average


def get_atomic_projection(specie,input_file="wannier.win",has_spin=False):
  """Get the matrix that projects onto a certain atom"""
  orbs = get_orbitals(specie,input_file=input_file) # read the orbitals
  nat = get_atoms_specie(specie,input_file=input_file) # number of atoms
  norb = get_num_wannier(input_file) # number of wannier orbitals
  proj = np.array([[0.0j for i in range(norb)] for j in range(norb)])
  for iat in range(nat): # loop over atoms of this type
    for iorb in orbs: # loop over orbitals
      i = get_index_orbital(specie,iat+1,iorb,input_file=input_file) - 1
      proj[i,i] = 1.0 # non vanishing
  if has_spin:
    from .increase_hilbert import spinful
    return spinful(proj)
  else: return proj





def read_supercell_hamiltonian(input_file="hr_truncated.dat",is_real=False,nsuper=1,
        has_spin=None):
  """Reads the Hamiltonian of read_hamiltonian and returns its supercell
  of nsuper repetitions along each lattice vector (a number, or one per
  direction)"""
  h = read_hamiltonian(input_file=input_file,is_real=is_real,
          has_spin=has_spin)
  hs = h.get_supercell(nsuper,sparse=False)
  if hasattr(h,"orbitals"): # the names, for every cell
    hs.orbitals = h.orbitals*(hs.intra.shape[0]//h.intra.shape[0])
  return hs


def save(output_file="wannier.xml",hamiltonian=None):
  """Saves a wannier hamiltonian in xml format. Every row of the matrices is
  an entry of the file: the rows of a spinful Hamiltonian, or of one with
  electron-hole degree of freedom, repeat the name and the position of their
  orbital, in the order that they have in the matrix"""
  import xml.etree.ElementTree as ET
  strf = "{:10.8f}".format  # float format
  if hamiltonian is None: # no hamiltonian provided
    hamiltonian = read_multicell_hamiltonian() # read hamiltonian
  else:
    hamiltonian = multicell.turn_multicell(hamiltonian)
  root = ET.Element("wannier") # root element
  nrow = hamiltonian.intra.shape[0] # rows of the matrices
  try: orbs = hamiltonian.orbitals # name of the orbitals
  except AttributeError: orbs = ["X,Y"]
  orbs = orbs*(len(hamiltonian.geometry.r)//len(orbs)) # for every cell
  orbs = [o for o in orbs for i in range(nrow//len(orbs))] # one per row
  geo = hamiltonian.geometry.copy() # geometry of the crystal
  geo.r = np.repeat(geo.r,nrow//len(geo.r),axis=0) # one position per row
  geo.r2xyz() # update x, y and z
  geo.get_fractional() # the three columns of frac_r
  frac_x,frac_y,frac_z = np.array(geo.frac_r).T
  #### start write the orbitals ###
  orbxml = ET.SubElement(root, "orbitals") # subelement orbitals
  fo = open("orbitals.wan","w") # human readable
  ffrac = open("fractional_coordinates.wan","w") # human readable
  freal = open("real_coordinates.wan","w") # human readable
  fo.write("# index, name,       position\n")
  ffrac.write("# position\n")
  freal.write("# position\n")
  for i in range(len(geo.r)):
    orbital = ET.SubElement(orbxml, "orbital") # subelement orbital
    ET.SubElement(orbital, "index").text = str(i)
    ET.SubElement(orbital, "atom_name").text = orbs[i].split(",")[0]
    ET.SubElement(orbital, "orbital_name").text = orbs[i].split(",")[1]
    ET.SubElement(orbital, "x").text = strf(geo.x[i])
    ET.SubElement(orbital, "y").text = strf(geo.y[i])
    ET.SubElement(orbital, "z").text = strf(geo.z[i])
    ET.SubElement(orbital, "frac_x").text = strf(frac_x[i])
    ET.SubElement(orbital, "frac_y").text = strf(frac_y[i])
    ET.SubElement(orbital, "frac_z").text = strf(frac_z[i])
    # human readable
    fo.write("    "+str(i+1)+"    "+orbs[i]+"    ")
    fo.write(strf(geo.x[i])+"    "+strf(geo.y[i])+"   "+strf(geo.z[i])+"  ")
    freal.write(strf(geo.x[i])+"    "+strf(geo.y[i])+"   "+strf(geo.z[i])+"\n")
    fo.write(strf(frac_x[i])+"    "+strf(frac_y[i])+"   "+strf(frac_z[i])+"\n")
    ffrac.write(strf(frac_x[i])+"      "+strf(frac_y[i])+"      "+strf(frac_z[i])+"\n")
  #### end write the orbitals ###
  fo.close()
  ffrac.close()
  freal.close()
  #### start write the geometry ###

  geoxml = ET.SubElement(root, "geometry") # subelement orbitals
  aname = ["a1","a2","a3"] # name of unit vectors
  aobj = [geo.a1,geo.a2,geo.a3]
  fg = open("geometry.wan","w") # geometry file
  fg.write("# unit cell vectors\n")
  for (an,ao) in zip(aname,aobj): # loop over vectors
    a1xml = ET.SubElement(geoxml, an) # subelement orbital
    ET.SubElement(a1xml, "x").text = strf(ao[0])
    ET.SubElement(a1xml, "y").text = strf(ao[1])
    ET.SubElement(a1xml, "z").text = strf(ao[2])
    fg.write(strf(ao[0])+"  "+strf(ao[1])+"  "+strf(ao[2])+"\n")
  fg.close()
  #### end write the geometry ###

  #### start write the hamiltonian ###
  
  ham = ET.SubElement(root, "hamiltonian") # subelement hamiltonian
  fo = open("hamiltonian.wan","w") # human readable
  fo.write("# nx, ny, nz, i, j, real, imaginary\n")
  # intracell object (workaround)
  intraobj = multicell.Hopping()
  intraobj.dir = [0,0,0] # store direction
  intraobj.m = hamiltonian.intra # store matrix
  for hop in [intraobj]+hamiltonian.hopping:
    d = hop.dir # direction
    m = hop.m # hopping matrix
    m = coo_matrix(m) # to coo matrix
    ii = m.row # row index
    jj = m.col # column idex
    data = m.data # data
    for (i,j,mij) in zip(ii,jj,data): # loop over elements
      dist = geo.r[i] - (geo.r[j]+d[0]*geo.a1+d[1]*geo.a2+d[2]*geo.a3)
      dist = np.sqrt(dist.dot(dist))
      element = ET.SubElement(ham, "hopping") # subelement hamiltonian
      ET.SubElement(element, "nx").text = str(d[0]) # element
      ET.SubElement(element, "ny").text = str(d[1]) # element
      ET.SubElement(element, "nz").text = str(d[2]) # element
      ET.SubElement(element, "i").text = str(i+1) # element
      ET.SubElement(element, "j").text = str(j+1) # element
      ET.SubElement(element, "iname").text = orbs[i] # element
      ET.SubElement(element, "jname").text = orbs[j] # element
      ET.SubElement(element, "real_amplitude").text = strf(mij.real) # element
      ET.SubElement(element, "imag_amplitude").text = strf(mij.imag) # element
      ET.SubElement(element, "distance").text = strf(dist) # element

      # human readable
      fo.write("   "+str(d[0])+"   "+str(d[1])+"   "+str(d[2])+"   ") 
      fo.write(str(i+1)+"    "+str(j+1)+"    ")
      fo.write(strf(mij.real)+"    "+strf(mij.imag)+"\n")
  fo.close() # close hamiltonian file
  #### end write the hamiltonian ###


  #### save everything ###
  tree = ET.ElementTree(root) # create whole tree
  tree.write(output_file) # write tree
  import xml.dom.minidom
  xml = xml.dom.minidom.parse(output_file)
  with open(output_file,"w") as f: f.write(xml.toprettyxml())





def save_readable(hamiltonian,output_file="hamiltonian.wan"):
  """Saves a wannier hamiltonian in xml format"""
  strf = "{:10.8f}".format  # float format
  hamiltonian = multicell.turn_multicell(hamiltonian)
  #### start write the hamiltonian ###
  fo = open(output_file,"w") # human readable
  fo.write("# nx, ny, nz, i, j, real, imaginary\n")
  # intracell object (workaround)
  class ObjHop: pass
  intraobj = ObjHop()
  intraobj.dir = [0,0,0] # store direction
  intraobj.m = hamiltonian.intra # store matrix
  for hop in [intraobj]+hamiltonian.hopping:
    d = hop.dir # direction
    m = hop.m # hopping matrix
    m = coo_matrix(m) # to coo matrix
    ii = m.row # row index
    jj = m.col # column idex
    data = m.data # data
    for (i,j,mij) in zip(ii,jj,data): # loop over elements
      # human readable
      fo.write("   "+str(d[0])+"   "+str(d[1])+"   "+str(d[2])+"   ") 
      fo.write(str(i+1)+"    "+str(j+1)+"    ")
      fo.write(strf(mij.real)+"    "+strf(mij.imag)+"\n")
  fo.close() # close hamiltonian file
  #### end write the hamiltonian ###







