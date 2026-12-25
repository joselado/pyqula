from .. import filewrite
import numpy as np
from . import fullgreen
from ..checkclass import is_iterable

def get_dos(self,energies=None,energy=None,write=None,nk=20,**kwargs):
    """The density of states of the central cell ic of the junction, by
    default the first one, (energies,dos) for a list of energies, or one
    number for energy=, which writes no file (device_dos). nk is the k-mesh
    along the interface of a 2D junction"""
    if energy is not None:
        if energies is not None:
            raise ValueError("give either energy, one number, or energies, "
                    "a list, not both")
        return self.get_coupled_central_dos(energy=energy,nk=nk,**kwargs)
    write = filewrite.resolve(write,True) # the call, else the global switch
    if energies is None: energies = np.linspace(-1.0,1.0,100)
    if self.dimensionality not in (1,2):
        raise NotImplementedError("the junction DOS is only implemented for "
                "1d and 2d junctions")
    ds = np.array([self.get_coupled_central_dos(energy=e,nk=nk,**kwargs)
                    for e in energies])
    if write: np.savetxt("DOS.OUT",np.array([energies,ds]).T)
    return energies,ds





def device_operator(HT,operator,what):
   """The matrix of the operator, in the unit cell of the lead, that a
   device quantity applies to the Green's function of each cell; None for
   no operator. Operator*g composed an operator with no matrix with g
   instead of applying it, and the trace after it failed on an Operator"""
   if operator is None: return None
   m = HT.Hr.get_operator(operator).get_matrix(required=False)
   if m is None:
       raise NotImplementedError(what+" applies the operator as one matrix "
               "of the unit cell of the lead, so it cannot take an operator "
               "that is defined only by its action on a state (\"unfold\", "
               "\"ipr\", \"energy\", the valley of a periodic lead); give a "
               "matrix or a named operator with one, such as \"sz\"")
   return m


def device_dos(HT,energy=0.0,mode="central",
        operator=None,ic=0,nk=20,**kwargs):
   """The density of states -Im Tr G/pi of a cell of the junction, from
   its full Green's function, with the normalization of h.get_dos and of
   the LDOS of the junction. It returned -Im Tr G, pi times the DOS, and
   so did get_dos, the coupled DOS and the kdos of a junction
   (bug_audit_12.md #15). In a 2D junction it is the average over nk
   momenta along the interface. ic is the central cell, a list of them for
   their sum, or None for the sum of all of them
   """
   if HT.dimensionality==2:
       # periodic mesh, k=0 and k=1 are the same point
       ks = np.linspace(0.,1.,nk,endpoint=False)
       return np.mean([device_dos(HT.generate(k),energy=energy,mode=mode,
                       operator=operator,ic=ic,**kwargs) for k in ks])
   operator = device_operator(HT,operator,"the device DOS")
   g = fullgreen.get_full_green(HT,energy,mode=mode,ic=ic,**kwargs)
   if ic is None or is_iterable(ic): # all the cells
       if len(g)==0:
           raise ValueError("the DOS of every central cell, ic=None, needs a "
                "junction with a central region, and this one was built "
                "without it")
       g0 = 0. # initialize
       for i in range(len(g)): # loop
         gi = g[i]
         if operator is not None: gi = operator@gi
         g0 = g0 + gi
       g = g0 # overwrite
   else: # specific cell, assume a single matrix has been returned
     if operator is not None: g = operator@g
   d = -np.trace(g.imag)/np.pi
   return d

