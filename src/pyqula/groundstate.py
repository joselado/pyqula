from __future__ import print_function
import numpy as np

from . import extract
from .check import require_nambu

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
    h = h.supercell(nrep)
    m = superconductivity.get_eh_sector_odd_even(h.intra,i=0,j=1)
    (ii,jj,ts) = extract.hopping_spinful(m,cutoff=cutoff)
    f = open(name,"w") # write file
    for (i,j,t) in zip(ii,jj,np.abs(ts)):
    #  if skip(h.geometry.r[i],h.geometry.r[j]): continue
      if i==j: continue
      f.write(str(h.geometry.r[i][0])+"  ")
      f.write(str(h.geometry.r[i][1])+"  ")
      f.write(str(h.geometry.r[j][0])+"  ")
      f.write(str(h.geometry.r[j][1])+"  ")
      f.write(strength_string(t)+"\n")
    f.close()



def hopping(h,name="HOPPING.OUT",nrep=3,skip = lambda r1,r2: False,
        spin_imbalance=False,cutoff=1e-2,mode="abs"):
  """Write the hopping between different sites in a file: the positions x
  and y of the two sites of each bond, and its value. cutoff is the weakest
  hopping written"""
  if h.has_eh: 
      h = h.copy()
      h.remove_nambu()
  h = h.supercell(nrep)
  if h.has_spin: 
      if spin_imbalance:
          (ii,jj,ts) = extract.hopping_spinful_difference(h.intra,
                  skip_same_site=True,cutoff=cutoff)
      else:
          h0 = h.copy()
          h0.remove_spin()
          (ii,jj,ts) = extract.hopping_spinless(h0.intra,cutoff=cutoff)
  else: (ii,jj,ts) = extract.hopping_spinless(h.intra,cutoff=cutoff)
  f = open(name,"w") # write file
  if mode=="abs": tso = np.abs(ts) 
  elif mode=="real": tso = ts.real 
  elif mode=="imag": tso = ts.imag
  else:
    raise ValueError("unknown mode; writing the hopping accepts 'abs', 'real' "
            "and 'imag'")
  for (i,j,t) in zip(ii,jj,tso):
    if skip(h.geometry.r[i],h.geometry.r[j]): continue
    if np.abs(t)<cutoff: continue
    if i==j: continue
    f.write(str(h.geometry.r[i][0])+"  ")
    f.write(str(h.geometry.r[i][1])+"  ")
    f.write(str(h.geometry.r[j][0])+"  ")
    f.write(str(h.geometry.r[j][1])+"  ")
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




