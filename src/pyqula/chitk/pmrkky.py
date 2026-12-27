
from __future__ import print_function
import numpy as np
from .. import algebra
from ..check import require_hermitian
from ..multicell import hopping_scale
from ..topologytk.green import scaled_energy


def explicit_rkky(h,ri=None,rj=None,nk=10,dj=None,ii=None,jj=None):
    """Compute the RKKY interaction explicitly by adding
    local exchange fields on the sites of h at the positions ri and rj, of
    strength dj (None: 0.1 times the largest hopping of h, so that J scales
    as the inverse of the energy unit of h).

    A position that several orbitals share gets the field on all of them, so
    J is the coupling of their total moments. The indices ii and jj take the
    place of ri and rj, and put each field on that one site of the geometry.

    With E(s,s') the total energy per cell with the fields s*dj and s'*dj
    along z on the two sites, at the filling of h, the coupling is

      J = -[E(+,+) - E(+,-) - E(-,+) + E(-,-)]/(8 dj^2),

    minus one half of the mixed second derivative of the energy, so that
    H = -J S_i.S_j and a positive J is ferromagnetic, with the scale of the
    linear response of chitk.magneticresponse. For a host with a
    magnetization or a spin-orbit coupling, whose coupling depends on the
    direction of the moments, it is the zz component. The four energies
    cancel the terms linear in one field, which are the moments of the host.

    The fields repeat in every cell and the filling is held, so in a metal J
    has an error that decreases with the size of the cell: on a chain in a
    Zeeman field 1 (onsite 0.5), J between first neighbors is -0.032 with 12
    sites per cell and -0.017 with 48, on meshes of 96 k-points of the chain
    in total, against -0.009 of the linear response of the infinite one.
    Check also that J does not change with dj: in a metal whose last shell of
    degenerate states is partly filled on the mesh it grows as 1/dj."""
    if ii is not None: ri = h.geometry.r[ii]
    if jj is not None: rj = h.geometry.r[jj]
    if ri is None:
      raise ValueError("explicit_rkky needs the position of the first "
              "impurity, pass it as ri")
    if rj is None:
      raise ValueError("explicit_rkky needs the position of the second "
              "impurity, pass it as rj")
    for name,r in [("ri",ri),("rj",rj)]: # the field is added on a site
        d2 = np.sum((h.geometry.r - np.array(r))**2,axis=1)
        if np.min(d2)>=1e-4: # the range of potentials.delta
            raise ValueError("explicit_rkky needs an impurity on a site of the "
                "unit cell, and "+name+"="+str(np.array(r))+" is on none")
    if dj is None: # follow the energy unit of the Hamiltonian
        dj = 0.1*(hopping_scale(h) or 1.) # 0.1 without any matrix element
    h0 = h.copy() # copy Hamiltonian
    h0.turn_spinful() # spinfull Hamiltonian
    filling = h0.get_filling(nk=nk) # get the filling of the Hamiltonian
    from ..potentials import delta
    def energy(si,sj): # total energy with the fields si*dj and sj*dj along z
        hf = h0.copy()
        for (i,r,s) in [(ii,ri,si),(jj,rj,sj)]: # the two local fields
            if i is None: # every orbital at the position
                hf.add_exchange(delta(r,v0=np.array([0.,0.,1.])*dj*s))
            else: # one site
                b = np.zeros((len(hf.geometry.r),3))
                b[i,2] = dj*s
                hf.add_exchange(b)
        fermi = hf.get_fermi4filling(filling,nk=nk) # at the same filling
        return hf.get_total_energy(nk=nk,fermi=fermi)
    # the mixed second difference has no term linear in one of the fields,
    # which a host with a moment has
    de = energy(1,1) - energy(1,-1) - energy(-1,1) + energy(-1,-1)
    return -de/(8.*dj**2) # return RKKY


# Poor man RKKY routines, using brute force energetics
# mainly for 0d, yet it can apply to 2d with PBC

def rkky_atom(hin,delta=None,i=None,filling=0.5):
  """Density response of every orbital to a local potential on site i:
  the occupied density with the onsite energy of site i lowered by delta,
  minus the one with it raised by delta. Divided by 2*delta it is row i
  of the static charge susceptibility -dn_j/dV_i; divided by delta it is
  the row rkky_atom_v1 returns for a spinless Hamiltonian. delta is by
  default 0.001 times the largest hopping."""
  if hin.dimensionality != 0: # only for 0d
    raise ValueError("rkky_atom is only for 0d Hamiltonians")
  if i is None: # default value
    raise ValueError("rkky_atom needs the index of the site, pass it as i")
  else: r0 = hin.geometry.r[i]
  require_hermitian(hin,"the density response of the RKKY interaction")
  if delta is None: delta = scaled_energy(hin,0.001)
  no = hin.intra.shape[0]
  def denshift(delta2):
    nfill = int(round(no*filling)) # filling
    def fermi(r):
      dr = r0 - np.array(r)
      dr = dr.dot(dr)
      if dr<0.1: return delta2
  #    if x<0.0 and y>0.0: return delta
      else: return 0.0
    h = hin.copy()
    # now perturb the hamiltonian
    h.shift_fermi(fermi)
    intra = h.intra # intraterm
    (evals,evecs) = algebra.eigh(intra)
    evecs = evecs.transpose()
    eper = 0.0 # perturbed energy
    den = evecs[0]*0.0 # initializa density
    for i in range(nfill): # loop over sites
      den += evecs[i]*np.conjugate(evecs[i]) # density
    return den.real
  denup,dendn = denshift(-delta),denshift(delta) # calculate density up and dn
  den = denup - dendn
  return den # return row of correlation matrix




def rkky_atom_v1(hin,delta=None,i=None,filling=0.5):
  if hin.dimensionality != 0: # only for 0d
    raise ValueError("rkky_atom_v1 is only for 0d Hamiltonians")
  if i is None: # default value
    raise ValueError("rkky_atom_v1 needs the index of the site, pass it as i")
  else: r0 = hin.geometry.r[i]
  require_hermitian(hin,"the density response of the RKKY interaction")
  if delta is None: delta = scaled_energy(hin,0.001)
  no = hin.intra.shape[0]
  def denshift(delta2):
    def fermi(r):
      dr = r0 - np.array(r)
      dr = dr.dot(dr)
      if dr<0.1: return delta2
  #    if x<0.0 and y>0.0: return delta
      else: return 0.0
    h = hin.copy()
    # now perturb the hamiltonian
    h.shift_fermi(fermi)
    intra = h.intra # intraterm
    (evals,evecs) = algebra.eigh(intra)
    evecs = evecs.transpose()
    return evals,evecs
  # get eigenvalues and eigenvectors for up/down
  eup,vup = denshift(-delta)
  edn,vdn = denshift(delta)
  # get fermi
  nfill = int(round(2*no*filling)) # filling
  es = sorted(np.concatenate((eup,edn))) # list of energies
  fermi = (es[nfill] + es[nfill-1])/2.0 # fermi energy
  mag = (vup[0]*0.).real # initialize
  for i in range(len(eup)):
    if eup[i]<fermi:
      dup = vup[i]*np.conjugate(vup[i]) # density up
      mag += dup.real # magnetization
    if edn[i]<fermi:
      ddn = vdn[i]*np.conjugate(vdn[i]) # density down
      mag -= ddn.real # magnetization
  return mag/delta # return row of correlation matrix


