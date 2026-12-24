# summy class for the kappa method

from .. import filewrite
import numpy as np

class DualLocalProbe():
    def __init__(self,LP,normal_gf=None):
        """The superconducting probe LP and a normal copy of it, with the
        pairing removed. normal_gf, if given, is the sample Green's
        function of the normal probe: a sample Green's function bound to
        a superconducting embedding is a function, which neither the copy
        nor remove_pairing changes, so the caller has to give the normal
        one explicitly"""
        self.SC_LP = LP.copy() 
        self.normal_LP = LP.copy()
        self.normal_LP.remove_pairing()
        from ..transporttk.kappa import normal_tip_is_frozen
        self.normal_LP.frozen_lead = normal_tip_is_frozen(LP)
        if normal_gf is not None: self.normal_LP.H.get_gf = normal_gf
    def set_i(self,i):
        self.SC_LP.i = i
        self.normal_LP.i = i
    def get_kappa(self,**kwargs):
        from ..transporttk.kappa import get_kappa_ratio
        return get_kappa_ratio(self,**kwargs)



def normal_embedding(self):
    """Copy of the embedding object with the pairing removed, both from
    the pristine Hamiltonian and from the defect matrix m"""
    from ..embedding import _embedded_cell
    En = self.copy()
    hm = _embedded_cell(self).copy() # the cell that m is the onsite of
    hm.intra = self.m # the defective onsite matrix
    hm.remove_pairing() # keep only the electron and hole sectors
    En.m = hm.intra
    En.H.remove_pairing()
    return En


def get_kappa(self,T=1e-2,write=None,nsuper=1,**kwargs):
    write = filewrite.resolve(write,True) # the call, else the global switch
    from .didv import embedded_probe,probe_gf
    from ..transporttk.localprobe import split_probe_keywords
    # the probe of the embedded cell, the cell of get_ldos and get_didv:
    # the defect supercell of the object enlarged by the outer nsuper
    probe,call = split_probe_keywords(kwargs)
    lp,g = embedded_probe(self,T=T,nsuper=nsuper,**probe)
    # the normal probe needs the Green's function of the normal sample,
    # the same embedding without pairing; the function above is bound to
    # the superconducting one, and remove_pairing does not change it
    Hn = normal_embedding(self)
    normal_gf = probe_gf(Hn,nsuper)
    dlp = DualLocalProbe(lp,normal_gf=normal_gf) # create a dual local probe
    # now that the methods are overwritten, lets compute
    ks = [] # conductances
    for i in range(len(g.r)): # loop over positions
        dlp.set_i(i) # update position
        # T is the transparency the kappa is taken at, as in
        # LocalProbe.get_kappa; get_kappa_ratio otherwise takes its own
        # default, not the T of this call
        ks.append(dlp.get_kappa(T=T,**call)) # compute this site
    if write:
        np.savetxt("KAPPAS.OUT",np.array([g.r[:,0],g.r[:,1],np.array(ks)]).T)
    return g.r[:,0],g.r[:,1],np.array(ks)







