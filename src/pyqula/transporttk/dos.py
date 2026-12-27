from .. import filewrite
import numpy as np
from . import fullgreen
from ..checkclass import is_iterable

def get_dos(self,energies=None,energy=None,write=None,nk=None,**kwargs):
    """The density of states of the central cell ic of the junction, by
    default the first one, (energies,dos) for a list of energies, or one
    number for energy=, which writes no file (device_dos). The average over
    the momentum along the interface of a 2D junction is adaptive, and nk
    selects a uniform mesh of nk momenta instead"""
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
        operator=None,ic=0,nk=None,**kwargs):
   """The density of states -Im Tr G/pi of a cell of the junction, from
   its full Green's function, with the normalization of h.get_dos and of
   the LDOS of the junction. ic is the central cell, a negative one counted
   from the last, a list of them for their sum, or None for the sum of all
   of them.

   In a 2D junction it is the average over the momentum along the
   interface, adaptive by default, with a relative error of 1e-2 set by
   the DOS without the operator (kaverage.k_average_array). It takes some
   hundreds of momenta per energy at delta=1e-2 and one or two thousand at
   the default delta, 1e-4 of the hopping. nk selects a uniform mesh of nk
   momenta instead,
   which is right only when it is finer than delta over the velocity."""
   def cell_dos(ht):
       """The DOS of a 1D junction without and with the operator"""
       op = device_operator(ht,operator,"the device DOS")
       g = fullgreen.get_full_green(ht,energy,mode=mode,ic=ic,**kwargs)
       if mode=="central" and (ic is None or is_iterable(ic)): # several
           if len(g)==0:
               raise ValueError("the DOS of every central cell, ic=None, "
                    "needs a junction with a central region, and this one "
                    "was built without it")
           g = sum(g) # one matrix
       g0 = g if op is None else op@g
       return np.array([-np.trace(g.imag)/np.pi,-np.trace(g0.imag)/np.pi])
   if HT.dimensionality==2:
       if nk is not None: # periodic mesh, k=0 and k=1 are the same point
           ks = np.linspace(0.,1.,nk,endpoint=False)
           return np.mean([cell_dos(HT.generate(k)) for k in ks],axis=0)[1]
       from .kaverage import k_average_array
       from .builder import PreparedSlices
       prepared = PreparedSlices(HT) # what the 1D junctions share
       return k_average_array(
               lambda k: cell_dos(HT.generate(k,prepared=prepared)),
               what="the DOS at energy %g"%energy)[1]
   return cell_dos(HT)[1]
