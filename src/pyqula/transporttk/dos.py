from .. import filewrite
import numpy as np
from . import fullgreen
from ..checkclass import is_iterable

def get_dos(self,energies=None,write=None,nk=20,**kwargs):
    """Compute density of states"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if energies is None: energies = np.linspace(-1.0,1.0,100)
    if self.dimensionality==1:
        ds = [self.get_coupled_central_dos(energy=e,**kwargs) for e in energies]
        if write: np.savetxt("DOS.OUT",np.array([energies,ds]).T)
        return energies,np.array(ds)
    if self.dimensionality==2:
        def fun(k,e):
            if self.dimensionality==2: # 2D heterostructure
                HT1 = self.generate(k) # generate heterostructure
                return HT1.get_coupled_central_dos(energy=e,**kwargs)
        # periodic mesh, k=0 and k=1 are the same point
        ks = np.linspace(0.,1.,nk,endpoint=False) # kpoints
        ds = [] # empty list
        for e in energies:
            ds.append(np.mean([fun(k,e) for k in ks]))
        return (energies,ds)
    else:
        raise NotImplementedError("the junction DOS is only implemented for "
                "1d and 2d junctions")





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
        operator=None,ic=0,**kwargs):
   """The density of states -Im Tr G/pi of a cell of the junction, from
   its full Green's function, with the normalization of h.get_dos and of
   the LDOS of the junction. It returned -Im Tr G, pi times the DOS, and
   so did get_dos, the coupled DOS and the kdos of a junction
   (bug_audit_12.md #15)
   """
   operator = device_operator(HT,operator,"the device DOS")
   g = fullgreen.get_full_green(HT,energy,mode=mode,ic=ic,**kwargs)
   if ic is None or is_iterable(ic): # all the cells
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

