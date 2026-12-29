"""The matrices a mean-field loop converged, and whether a Hamiltonian is
still the state of its loop.

A Hamiltonian can be changed after its loop, and it keeps the interaction and
the record of that loop (h.V, h.nk, h.filling). Its bands and its DOS are then
those of the new Hamiltonian. A response dressed with the recorded interaction
is not a response of any state, since the mean field in the matrices is not
the one of the new occupied states. On the honeycomb antiferromagnet (U=4,
half filling, nk=6) with a sublattice mass of 1, which keeps the spin rotation
symmetry, the magnon at q=0 is at zero when the mass is there in the loop and
at 1.26 when it is added after it.

So a loop stores its matrices in h.loop_matrices, and the dressed responses
call require_loop_state. A supercell, a rotation of the spin or a gauge
transformation changes the matrices and not the state: it keeps the levels on
the mesh of the loop, and a new term moves them. The levels are computed only
when the matrices are not the stored ones.
"""
import numpy as np

LEVEL_TOL = 1e-9 # in units of the largest level, above the rounding only
OCCUPATION_TOL = 1e-6 # change of an occupation that a rigid shift may make


class LoopMatrices():
    """The matrices of the Hamiltonian h at the end of its loop, with the
    mesh and the temperature of the loop. It is never changed, so the copies
    of h share it"""
    def __init__(self,h):
        self.hoppings = h.get_multihopping().copy().get_dict()
        self.has_eh = h.has_eh
        # whether the loop converged a pairing (superscf.record_loop_state)
        self.condensate = bool(getattr(h,"condensate",None))
        self.dimensionality = h.dimensionality
        self.nk = getattr(h,"nk",None)
        self.T = h.temperature or 0.
        self.error = getattr(h,"matrix_error",None) or 0.
    def __deepcopy__(self,memo): return self
    def scaled(self,a):
        """The same state in another unit of energy, a>0"""
        from copy import copy
        out = copy(self)
        out.hoppings = {d:a*m for (d,m) in self.hoppings.items()}
        out.T,out.error = a*self.T,a*self.error
        return out
    def electrons(self):
        """The same without the holes and the pairing"""
        from copy import copy
        from ..superconductivity import get_eh_sector
        out = copy(self)
        out.hoppings = {d:get_eh_sector(m,i=0,j=0)
                        for (d,m) in self.hoppings.items()}
        out.has_eh = False
        return out
    def levels(self):
        """The sorted levels on the mesh, or None without a mesh or for a
        cell too large for a dense diagonalization"""
        from .. import limits
        n = next(iter(self.hoppings.values())).shape[0]
        if n>limits.densedimension: return None
        if self.dimensionality>0 and self.nk is None: return None
        from ..algebra import todense
        from ..kpointstk.kmesh import kmesh
        from ..htk.eigenvectors import peigvalsh_bloch
        ms = [(np.array(d),np.array(todense(m),dtype=np.complex128))
              for (d,m) in self.hoppings.items()]
        def hk(k):
            return sum(m*np.exp(2j*np.pi*np.dot(d,k)) for (d,m) in ms)
        ks = np.array(kmesh(self.dimensionality,nk=self.nk))
        return np.sort(np.ravel(peigvalsh_bloch(hk,ks)))


def _max_difference(a,b):
    """The largest element of the difference of two sets of hoppings,
    infinite for cells of different size"""
    out = 0.
    for d in set(a)|set(b):
        if d in a and d in b:
            if a[d].shape!=b[d].shape: return np.inf
            m = a[d]-b[d]
        else: m = a[d] if d in a else b[d]
        out = max(out,float(abs(m).max()))
    return out


def record_loop_matrices(h):
    """Store in h, the Hamiltonian at the end of a loop, its matrices. An
    embedded cell has no dressed response, and stores none"""
    from ..embedding import Embedding
    h.loop_matrices = None if isinstance(h,Embedding) else LoopMatrices(h)


def is_loop_state(h):
    """Whether h is the state of the loop that made it, up to the error of
    the loop, a change of the basis or of the cell, and a shift of the energy
    that leaves the occupations as they are. True also for a Hamiltonian
    without h.loop_matrices, from no loop or from an old file, and for a
    non-Hermitian one, whose levels are not compared.

    The pairing enters only when the loop ended with a condensate. After any
    other loop, of the normal state or with the Nambu spinor, a pairing is a
    gap set by hand, which the dressed responses serve
    (chitk.channelchi.sums_every_state)"""
    old = getattr(h,"loop_matrices",None)
    if old is None or h.non_hermitian: return True
    new = LoopMatrices(h)
    if not (new.has_eh and old.has_eh and old.condensate): # electrons alone
        if new.has_eh: new = new.electrons()
        if old.has_eh: old = old.electrons()
    largest = max(float(abs(m).max()) for m in old.hoppings.values())
    if _max_difference(new.hoppings,old.hoppings)<=max(old.error,
            1e-10*largest): return True
    e0,e1 = old.levels(),new.levels()
    if e0 is None or e1 is None or len(e0)!=len(e1): return False
    tol = LEVEL_TOL*max(np.max(np.abs(e0)),np.max(np.abs(e1)))
    shift = np.mean(e1-e0)
    if np.max(np.abs(e1-e0-shift))>tol: return False
    if abs(shift)>tol: # a new Fermi level, which a gap does not see
        from ..chitk.kernelchern import fermi_occupations
        change = fermi_occupations(e1,old.T) - fermi_occupations(e0,old.T)
        return bool(np.max(np.abs(change))<=OCCUPATION_TOL)
    return True


def require_loop_state(h):
    """Refuse a response dressed with the interaction that the loop of h
    recorded when h is not the state of that loop any more"""
    if getattr(h,"loop_matrices",None) is None: return
    if not is_loop_state(h):
        raise ValueError("this Hamiltonian was changed after its mean-field "
            "loop (a new term, another filling, or a cell cut out of it), so "
            "it is not self-consistent with the interaction that the loop "
            "recorded, and a response dressed with it is wrong: the "
            "Goldstone mode of a magnet is not at zero energy. Add the term "
            "before get_mean_field_hamiltonian, or converge the changed "
            "Hamiltonian again. To dress it as it is, set "
            "h.loop_matrices = None")
    if not h.non_hermitian: # the matrices of this basis, for the next call
        record_loop_matrices(h)
