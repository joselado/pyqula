# woorkaround for non Hermitian Hamiltonians

from .. import filewrite
from .. import keywords
import numpy as np
from ..dos import get_dos_general

@keywords.renamed_keywords(use_kpm=keywords.use_kpm_alias)
def get_dos(self,mode="ED",use_kpm=False,biorthogonal=False,**kwargs):
    """Density of states of a non-Hermitian Hamiltonian.

    Only exact diagonalization is available here: the KPM and adaptive
    modes of the Hermitian get_dos_general both assume a real spectrum.
    The mode used to be overwritten with "ED" unconditionally, so every
    mode string -- a typo included -- silently returned the ED result.

    biorthogonal: which of the two spectral functions of a non-Hermitian
    Hamiltonian is summed over the Brillouin zone, as in get_kdos_bands.
    False (the default) broadens each state at Re E with a Lorentzian of
    width delta, weighted by its right eigenvector if there is an
    operator; True is -Im Tr[O G]/pi with G = (w + i delta - H)^-1, which
    broadens each state by its lifetime as well (see dos_biorthogonal)."""
    from ..dos import get_dos_modes
    mode = keywords.canonical(mode,get_dos_modes()) # any case
    if use_kpm or mode!="ED":
        raise NotImplementedError("the non-Hermitian DOS only implements "
                "mode='ED'; '"+str(mode)+"' assumes a real spectrum "
                "(the KPM and adaptive modes expand in Chebyshev "
                "polynomials of a Hermitian matrix)")
    if biorthogonal: return dos_biorthogonal(self,**kwargs)
    return get_dos_general(self,mode="ED",**kwargs)



def dos_biorthogonal(h,energies=np.linspace(-4.0,4.0,400),nk=None,
        delta=None,ks=None,random=False,operator=None,write=None,
        chunk=2000,**kwargs):
    """The Brillouin-zone average of the biorthogonal spectral function,
    -Im Tr[O G(k,w)]/pi with G = (w + i delta - H_k)^-1, from the
    eigenstates: sum_n w_n/(w + i delta - E_n) over every state of every
    kpoint, with w_n = <L_n|O|R_n>/<L_n|R_n> (one without an operator) and
    E_n complex. The k-mesh, the default broadening and the normalization
    are the ones of the right-eigenvector DOS (dos.dos_kmesh), so that the
    two differ only in the spectral function they sum"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    from ..kpointstk.broadening import mesh_and_delta
    from ..kpointstk.kmesh import kpoint_pieces
    from ..dos import write_dos
    from ..topologytk.green import scaled_energy
    if kwargs.get("eigmode","complex")!="complex":
        raise ValueError("the biorthogonal spectral function needs the "
                "complex eigenvalues, whose imaginary part broadens each "
                "state, so it takes no eigmode='"+str(kwargs["eigmode"])+"'")
    if ks is None: nk,delta = mesh_and_delta(h,nk=nk,delta=delta)
    elif delta is None: delta = scaled_energy(h,.05)
    energies = np.array(energies,dtype=float)
    ys,nkp = np.zeros(len(energies)),0 # accumulated -Im of the poles
    for piece in kpoint_pieces(h,nk=nk,ks=ks,random=random):
        out = h.get_bands(kpath=piece,operator=operator,biorthogonal=True,
                write=False,**kwargs)
        es = np.asarray(out[1]) # complex eigenvalues of every kpoint
        ws = np.asarray(out[2]) if len(out)>2 else np.ones(len(es))
        for i0 in range(0,len(es),chunk): # a block of poles at a time
            g = ws[None,i0:i0+chunk]/(energies[:,None] + 1j*delta
                    - es[None,i0:i0+chunk])
            ys += -np.sum(g,axis=1).imag
        nkp += len(piece)
    ys = ys/np.pi/nkp # per kpoint, as dos_kmesh normalizes
    if write: write_dos(energies,ys) # in a file
    return (energies,ys)
