# library to calculate transpot in multiterminal devices

import numpy as np
from . import neighbor
from .algebra import dagger,inv

def _to_next_cell(a1,lead,center):
  """The step from a cell of a lead to the next one, away from the center:
  a1 or -a1, the one whose displaced cell stays farther from the sites of
  the center, by the smallest distance between two sites. When both are at
  the same distance, a1 is taken as the step towards the center"""
  (lead,center) = (np.array(lead),np.array(center))
  def distance(step): # of the displaced cell to the center
    dr = lead[:,None,:] + step - center[None,:,:]
    return np.sqrt(np.min(np.sum(dr**2,axis=2)))
  if distance(a1)>distance(-a1)+1e-6: return a1
  else: return -a1


class Device():
  """ Device with leads and scattering part"""
  def __init__(self):
    self.leads = [] # empty list of leads
  def biterminal(self,right_g=None,left_g=None,central_g=None,fun=None,
                    disorder=0.0):
    """Create the matrices for a biterminal device, based on geometries.

    right_g and left_g are the cells of the leads that touch the central
    region central_g. Each lead goes on along its lattice vector a1, away
    from the central region whatever the sign of a1"""
    if fun is None: # no function provided
      def fun(r1,r2):
        dr = r1-r2
        if .7<dr.dot(dr)<1.3: return True
        else: return False
    leadr = Lead() # right lead
    leadl = Lead() # left lead
    Rr = right_g.r # positions
    Lr = left_g.r # positions
    Cr = central_g.r # positions
    leadr.intra = neighbor.parametric_hopping(Rr,Rr,fun) # intra term
    leadl.intra = neighbor.parametric_hopping(Lr,Lr,fun) # intra term
    intra = neighbor.parametric_hopping(Cr,Cr,fun) # intra term
    for i in range(intra.shape[0]): # add disorder
      intra[i,i] += disorder*(np.random.random()-.5)
    self.intra = intra # store
    leadr.coupling = neighbor.parametric_hopping(Rr,Cr,fun) # coupling
    leadl.coupling = neighbor.parametric_hopping(Lr,Cr,fun) # coupling
    # now coupling within the lead
    Rr_dis = [r+_to_next_cell(right_g.a1,Rr,Cr) for r in Rr] # displace
    Lr_dis = [r+_to_next_cell(left_g.a1,Lr,Cr) for r in Lr] # displace
    leadr.inter = neighbor.parametric_hopping(Rr,Rr_dis,fun) # intra term
    leadl.inter = neighbor.parametric_hopping(Lr,Lr_dis,fun) # intra term
    # store positions
    leadr.r = Rr
    leadl.r = Lr
    self.r = Cr
    # store leads
    self.leads = [leadr,leadl] # store the leads
  def write(self):
    """Write positions of the atoms"""
    np.savetxt("CENTRAL.XYZ",self.r) # write central
    for i in range(len(self.leads)): 
      np.savetxt("LEAD_"+str(i)+".XYZ",self.leads[i].r) # write lead
    
  def transmission(self,energy=0.0):
    """Calculate the transmission"""
    return landauer(self,energy)
  def write_current(self,energy=0.0):
    """Write the local density of states of each site of the central
    region at one energy, central_density, in CURRENT.OUT"""
    den = central_density(self,energy=energy)
    from .ldos import write_ldos
    write_ldos(self.r[:,0],self.r[:,1],den,output_file="CURRENT.OUT")



class Lead():
  """ Class for a lead"""
  intra = None  # intraterm
  inter = None  # interterm
  coupling = None  # coupling to the center
  def get_delta(self):
    """The default broadening, 1e-5 times the largest hopping of the lead"""
    from .transporttk.selfenergy import lead_unit
    return 1e-5*lead_unit(self.intra,self.inter)
  def get_green(self,energy,delta=None):
    """ Get surface green function"""
    from .transporttk.selfenergy import lead_green
    if delta is None: delta = self.get_delta()
    return lead_green(self.intra,self.inter,energy=energy,delta=delta)[1]
  def get_selfenergy(self,energy,delta=None):
    """ Get selfenergy"""
    gr = self.get_green(energy,delta=delta) # get greenfunction
    t = self.coupling # coupling
    selfenergy = dagger(t) @ gr @ t 
    return selfenergy


def landauer(d,energy,ij=[(0,1)],delta=None):
  """ Calculate landauer tranmission between leads i,j """
  Ms = landauer_matrix(d,energy,ij=ij,delta=delta) # matrix
  Ts = [np.trace(m) for m in Ms]
  return Ts


def landauer_matrix(d,energy,ij=[(0,1)],delta=None):
  """Return the Landauer matrices. delta is the broadening, 1e-5 times the
  hopping of the leads by default"""
  if delta is None: delta = min(l.get_delta() for l in d.leads)
  ss = [l.get_selfenergy(energy,delta=delta) for l in d.leads]
  # sum of selfenergies
  ssum = ss[0]*0.  
  for s in ss:  ssum += s # sum the selfenergies
  # identity matrix
  iden = np.identity(d.intra.shape[0])
  # calculate central green function
  # (this used to use the .I attribute and elementwise products of the
  # removed numpy.matrix, so it raised on a plain array)
  gc = inv((energy + delta*1j)*iden -  d.intra - ssum)
  # calculate transmission
  ts = [] # empty list
  for (i,j) in ij: # loop over pairs
    # calculate spectral functions of the leads
    gammai = 1j*(ss[i]-dagger(ss[i])) # gamma function
    gammaj = 1j*(ss[j]-dagger(ss[j])) # gamma function
    # calculate transmission, Tr[Gamma_i G Gamma_j G^dag]
    t = (gammai@gc@dagger(gammaj)@dagger(gc)).real
    ts.append(t) # add to the list
  return ts # return list




def central_density(d,energy,delta=None):
  """The local density of states -Im G_ii/pi of each site of the central
  region, coupled to all the leads"""
  if delta is None: delta = min(l.get_delta() for l in d.leads)
  ss = [l.get_selfenergy(energy,delta=delta) for l in d.leads]
  # sum of selfenergies
  ssum = ss[0]*0.  
  for s in ss:  ssum += s # sum the selfenergies
  # identity matrix
  iden = np.identity(d.intra.shape[0])
  # calculate central green function
  gc = inv((energy + delta*1j)*iden -  d.intra - ssum)
  # local density of states
  den = np.array([-gc[i,i].imag/np.pi for i in range(gc.shape[0])])
  return den # return list

