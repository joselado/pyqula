from .. import filewrite
from ..transporttk.localprobe import split_probe_keywords
import numpy as np

# routines to compute the dIdV using the embedding method


def probe_gf(eb,nsuper):
    """The Green's function a LocalProbe reads, for the cell of the embedding
    eb. The probe also passes the options of the bulk Green's function of a
    crystal (mode, gtype, numba), and the embedding has its own, eb.gf_mode"""
    def get_gf(energy=0.,delta=1e-2,mode=None,gtype=None,numba=None):
        return eb.get_gf(energy=energy,delta=delta,nsuper=nsuper)
    return get_gf


def embedded_probe(self,T=1e-2,nsuper=1,**kwargs):
    """The LocalProbe of the embedded cell of self and the geometry of
    that cell. The cell is the one of get_gf and get_ldos
    (ldos.embedded_hamiltonian): the defect supercell of the object
    (Embedding(h,m=...,nsuper=...)), enlarged by the outer supercell
    nsuper of the call. It used to be built from self.H alone, so the
    defect supercell of the object was dropped (bug_audit_12.md #42)"""
    from ..transporttk.localprobe import LocalProbe,require_sample_basis
    from .ldos import embedded_hamiltonian,embedded_geometry
    # Build LocalProbe from the pristine Hamiltonian (self.H), not the
    # Embedding object itself: LocalProbe.__init__ needs real Hamiltonian
    # attributes (is_multicell, get_no_multicell, intra/tx/ty for
    # make_compatible) that Embedding doesn't provide, and would crash
    # with AttributeError otherwise. lp.H gets overwritten below anyway,
    # so this changes nothing about what LocalProbe ends up using.
    Hc = self.copy() # copy of the embedding object itself (defect + selfenergy)
    lp = LocalProbe(self.H,T=T,**kwargs) # local probe object
    lp.reuse_gf = True # reuse the Green's function
    # now we will overwrite a few objects
    g = embedded_geometry(self,nsuper=nsuper) # geometry of the embedded cell
    # for the selfenergy, the intracell is picked from lp.H; the copy keeps
    # the get_gf below off self.H, which embedded_hamiltonian returns
    # itself when there is no supercell
    lp.H = embedded_hamiltonian(self,nsuper=nsuper).copy()
    # the Green's function is now directly computed for the embedded cell
    lp.H.get_gf = probe_gf(Hc,nsuper)
    require_sample_basis(lp.H,lp.lead) # this function is not lifted
    return lp,g


def get_didv(self,T=1e-2,write=None,nsuper=1,**kwargs):
    """The dI/dV map on every site of the embedded cell, the cell of
    get_ldos: the defect supercell of the object enlarged by the outer
    supercell nsuper"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    probe,call = split_probe_keywords(kwargs)
    lp,g = embedded_probe(self,T=T,nsuper=nsuper,**probe)
    # the probe-lead selfenergy (lead=0) doesn't depend on the site index
    # i (see LocalProbe.get_selfenergy), so it only needs to be solved
    # once here and reused for every site below, instead of redone via a
    # full Sancho-Rubio renormalization on each one of potentially many
    # sites in the map.
    lp.reuse_selfenergy = True
    Gs = [] # conductances
    for i in range(len(g.r)): # loop over positions
        lp.i = i # update position
        Gs.append(lp.didv(**call)) # compute this site
    if write:
        np.savetxt("DIDV.OUT",np.array([g.r[:,0],g.r[:,1],np.array(Gs)]).T)
    return g.r[:,0],g.r[:,1],np.array(Gs)




def get_didv_single(self,T=1e-2,write=None,i=0,nsuper=1,**kwargs):
    """The dI/dV on the site i of the embedded cell, the cell of get_didv"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    probe,call = split_probe_keywords(kwargs)
    lp,g = embedded_probe(self,T=T,nsuper=nsuper,**probe)
    lp.i = i # update position
    return lp.didv(**call) # compute this site

