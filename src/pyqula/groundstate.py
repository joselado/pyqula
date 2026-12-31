from __future__ import print_function
import numpy as np
from scipy.sparse import csc_matrix

from . import extract
from .check import require_nambu
from .geometry import positions_on_crystal

def swave(h,name="SWAVE.OUT",nrep=3):
  """Write the swave pairing of a Hamiltonian"""
  require_nambu(h,"writing the s-wave pairing")
  d = h.extract("swave") # get the pairing
  g = h.geometry # get the geometry
  g.write_profile(np.abs(d),name="AMPLITUDE_"+name,
          normal_order=True,nrep=nrep)
  g.write_profile(np.angle(d)/(2*np.pi),name="PHASE_"+name,
          normal_order=True,nrep=nrep)
  return



  
  
def strength_string(t):
    """The strength t of a bond as it is written in a file, with 4 decimals,
    or with 2 significant digits when it is weaker than 1e-3"""
    if t==0.: return str(t)
    decimals = max(4,1-int(np.floor(np.log10(np.abs(t)))))
    return str(np.round(t,decimals))


def anomalous_hopping(h,name="ANOMALOUS_HOPPING.OUT",nrep=3,
        cutoff=1e-6):
    """Write in a file the pairing between different sites: the positions x
    and y of the two sites of each bond, and its strength. cutoff is the
    weakest pairing written"""
    from. import superconductivity
    require_nambu(h,"writing the anomalous hopping")
    g = h.geometry
    h = h.supercell(nrep)
    r = positions_on_crystal(g,h.geometry) # the sites of the cells of g
    m = superconductivity.get_eh_sector_odd_even(h.intra,i=0,j=1)
    (ii,jj,ts) = extract.hopping_spinful(m,cutoff=cutoff)
    f = open(name,"w") # write file
    for (i,j,t) in zip(ii,jj,np.abs(ts)):
    #  if skip(r[i],r[j]): continue
      if i==j: continue
      f.write(str(r[i][0])+"  ")
      f.write(str(r[i][1])+"  ")
      f.write(str(r[j][0])+"  ")
      f.write(str(r[j][1])+"  ")
      f.write(strength_string(t)+"\n")
    f.close()



def spinless_hopping(m,mode="abs"):
  """The hopping between sites of a spinful matrix, one number per pair of
  sites that does not depend on the spin axis: for mode="abs" the norm of the
  2x2 spin block, sqrt(sum |t|^2/2), as extract.hopping_spinful takes it, and
  otherwise the average of the two spins, which keeps the sign and the phase
  and is zero for a hopping that is only spin-orbit coupling. Both are |t|
  and t for a spin-independent hopping t"""
  m = csc_matrix(m)
  if mode!="abs": return (m[0::2,0::2] + m[1::2,1::2])/2.
  m2 = abs(m).power(2)
  return ((m2[0::2,0::2] + m2[0::2,1::2] + m2[1::2,0::2]
          + m2[1::2,1::2])/2.).sqrt()


def hopping(h,name="HOPPING.OUT",nrep=3,skip = lambda r1,r2: False,
        spin_imbalance=False,cutoff=1e-2,mode="abs"):
  """Write the hopping between different sites in a file: the positions x
  and y of the two sites of each bond, and its value: the strength for
  mode="abs", or the real or the imaginary part for "real" and "imag". With
  spin it does not depend on the spin axis: "abs" is the norm of the spin
  block, and "real" and "imag" take the average of the two spins, so a bond
  that is only spin-orbit coupling appears in "abs" alone.
  spin_imbalance=True writes |t_up| - |t_dn| instead. cutoff is the weakest
  hopping written"""
  if h.has_eh: 
      h = h.copy()
      h.remove_nambu()
  from .htk.supercell import uncut_supercell
  g = h.geometry
  h = uncut_supercell(h,nrep)
  r = positions_on_crystal(g,h.geometry) # the sites of the cells of g
  if h.has_spin: 
      if spin_imbalance:
          (ii,jj,ts) = extract.hopping_spinful_difference(h.intra,
                  skip_same_site=True,cutoff=cutoff)
      else:
          m = spinless_hopping(h.intra,mode=mode)
          (ii,jj,ts) = extract.hopping_spinless(m,cutoff=cutoff)
  else: (ii,jj,ts) = extract.hopping_spinless(h.intra,cutoff=cutoff)
  f = open(name,"w") # write file
  if mode=="abs": # the imbalance keeps its sign
    tso = ts if spin_imbalance and h.has_spin else np.abs(ts)
  elif mode=="real": tso = ts.real 
  elif mode=="imag": tso = ts.imag
  else:
    raise ValueError("unknown mode; writing the hopping accepts 'abs', 'real' "
            "and 'imag'")
  for (i,j,t) in zip(ii,jj,tso):
    if skip(r[i],r[j]): continue
    if np.abs(t)<cutoff: continue
    if i==j: continue
    f.write(str(r[i][0])+"  ")
    f.write(str(r[i][1])+"  ")
    f.write(str(r[j][0])+"  ")
    f.write(str(r[j][1])+"  ")
    f.write(strength_string(t)+"\n")
  f.close()



def mz(h,name="MZ.OUT"):
  """Write the z component of the exchange field of every site"""
  ms = h.extract("mz")
  np.savetxt(name,np.array([range(len(ms)),ms]).T)



def magnetization(h):
  """Write the three components of the exchange field of every site"""
  mx,my,mz = h.extract("mx"),h.extract("my"),h.extract("mz")
  np.savetxt("MAGNETIZATION_X.OUT",np.array([h.geometry.x,h.geometry.y,mx]).T)
  np.savetxt("MAGNETIZATION_Y.OUT",np.array([h.geometry.x,h.geometry.y,my]).T)
  np.savetxt("MAGNETIZATION_Z.OUT",np.array([h.geometry.x,h.geometry.y,mz]).T)




