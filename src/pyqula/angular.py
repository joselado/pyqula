from __future__ import print_function
import numpy as np


def ylm2xyz_l1():
  """Return the matrix that converts the cartesian into spherical harmonics"""
  m = np.array([[0.0j for i in range(3)] for j in range(3)])
  s2 = np.sqrt(2.)
  m[1,2] = 1. # pz
  m[0,0] = 1./s2 # dxz
  m[2,0] = -1./s2 # dxz
  m[0,1] = 1j/s2 # dyz
  m[2,1] = 1j/s2 # dyz
  return m


def ylm2xyz_l2():
  """Return the matrix that converts the cartesian into spherical harmonics"""
  m = np.array([[0.0j for i in range(5)] for j in range(5)])
  s2 = np.sqrt(2.)
  m[2,0] = 1. # dz2
  m[1,1] = 1./s2 # dxz
  m[3,1] = -1./s2 # dxz
  m[1,2] = 1j/s2 # dyz
  m[3,2] = 1j/s2 # dyz
  m[0,3] = 1j/s2 # dxy
  m[4,3] = -1j/s2 # dxy
  m[0,4] = 1./s2 # dx2y2
  m[4,4] = 1./s2 # dx2y2
  return m # return change of bassi matrix


# names of orbitals
dorbs = ["dz2","dxz","dyz","dxy","dx2-y2"]
porbs = ["px","py","pz"]

def names_soc_orbitals(specie):
  """Names of the orbitals, order coherent with angular change of basis"""
  name = get_element(specie) # get the true name of the atom
  datoms = ["Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn"]
  datoms += ["Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd"]
  datoms += ["Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg"]
  patoms = ["B","C","N","O","F","P"]
  patoms += ["Al","Si","P","S","Cl"]
  patoms += ["Ga","Ge","As","Se","Br"]
  patoms += ["In","Sn","Sb","Te","I"]
  patoms += ["Tl","Pb","Bi","Po","At"]
  if name in datoms: return dorbs # for dorbitals
  elif name in patoms: return porbs # for dorbitals
  else:
    raise ValueError("no spin-orbit orbital basis is tabulated for this "
            "element; only p-block and d-block elements are")



def get_element(name):
  """Gets the true name of an element, assumes that there might be a number"""
  out = "" # initialize
  if name[-1] in [str(i) for i in range(10)]:
    for i in range(len(name)-1): # except the last one
      out += name[i] # add to the string
    return get_element(out) # recall the function, just in case two digits
  return name


