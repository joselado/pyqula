"""The matrices a mean-field loop converged, and whether a Hamiltonian is
still the state of its loop.

A Hamiltonian can be changed after its loop, and it keeps the interaction and
the record of that loop (h.V, h.nk, h.filling). Its bands and its DOS are then
those of the new Hamiltonian. When the change moves the occupied states, a
response dressed with the recorded interaction is not a response of any state,
since the mean field in the matrices is not the one of the new occupied
states. On the honeycomb antiferromagnet (U=4, half filling, nk=6) with a
sublattice mass of 1, which keeps the spin rotation symmetry, the magnon at
q=0 is at zero when the mass is there in the loop and at 1.26 when it is added
after it.

So a loop stores its matrices in h.loop_matrices, and the dressed responses
and the excitons call require_loop_state. A supercell, a rotation of the spin
or a gauge transformation changes the matrices and not the state: it keeps the
levels on the mesh of the loop. A new term moves them. The mean field is a
function of the density matrix, so the state is still self-consistent when the
term leaves the density matrix as it is: a Zeeman field along the moments of a
gapped antiferromagnet, or in any direction in a semiconductor without
moments. The levels are computed only when the matrices are not the stored
ones, and the density matrices only when the levels moved.
"""
import numpy as np

LEVEL_TOL = 1e-9 # in units of the largest level, above the rounding only
OCCUPATION_TOL = 1e-6 # largest change of an element of the density matrix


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
        if not self.has_levels(): return None
        from ..htk.eigenvectors import peigvalsh_bloch
        return np.sort(np.ravel(peigvalsh_bloch(*self.bloch())))
    def has_levels(self):
        """Whether there is a mesh and a cell that a dense diagonalization
        takes"""
        from .. import limits
        if self.size()>limits.densedimension: return False
        return self.dimensionality==0 or self.nk is not None
    def size(self): return next(iter(self.hoppings.values())).shape[0]
    def bloch(self):
        """The Bloch Hamiltonian as a function of k, and the k-points of the
        mesh"""
        from ..algebra import todense
        from ..kpointstk.kmesh import kmesh
        ms = [(np.array(d),np.array(todense(m),dtype=np.complex128))
              for (d,m) in self.hoppings.items()]
        def hk(k):
            return sum(m*np.exp(2j*np.pi*np.dot(d,k)) for (d,m) in ms)
        return hk,np.array(kmesh(self.dimensionality,nk=self.nk))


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


def _same_mesh(new,old):
    """Whether two LoopMatrices have the same cell, basis and mesh, so that
    their density matrices can be compared element by element"""
    if new.has_eh!=old.has_eh or new.dimensionality!=old.dimensionality:
        return False
    if not (new.has_levels() and old.has_levels()): return False
    if new.size()!=old.size(): return False
    if old.dimensionality==0: return True
    from ..kpointstk.kmesh import nk_per_direction
    d = old.dimensionality
    return np.array_equal(nk_per_direction(new.nk,d),nk_per_direction(old.nk,d))


def same_density_matrix(new,old,tol):
    """Whether two LoopMatrices of the same cell, basis and mesh have the same
    density matrix at every k-point, with the occupations at the temperature
    of the loop old, to OCCUPATION_TOL in every element. tol is the one of a
    level at the Fermi energy (chitk.chiAB.degenerate_tol). False when the
    cell, the basis or the mesh is another one"""
    if not _same_mesh(new,old): return False
    from ..chitk.kernelchern import fermi_occupations
    from ..htk.eigenvectors import peigh_bloch,bloch_chunks
    (hnew,ks),(hold,_) = new.bloch(),old.bloch()
    def density_matrix(hk,k):
        es,ws = peigh_bloch(hk,k) # the states are the columns of ws
        ws = np.asarray(ws)
        f = fermi_occupations(np.asarray(es),old.T,tol)
        return (ws*f[:,None,:])@np.conj(np.swapaxes(ws,1,2))
    for c in bloch_chunks(hold,ks): # one piece of the mesh at a time
        d = density_matrix(hnew,ks[c]) - density_matrix(hold,ks[c])
        if np.max(np.abs(d))>OCCUPATION_TOL: return False
    return True


def record_loop_matrices(h):
    """Store in h, the Hamiltonian at the end of a loop, its matrices. An
    embedded cell has no dressed response, and stores none"""
    from ..embedding import Embedding
    h.loop_matrices = None if isinstance(h,Embedding) else LoopMatrices(h)


def is_loop_state(h):
    """Whether h is the state of the loop that made it, up to the error of
    the loop, a change of the basis or of the cell, and a term that leaves the
    density matrix as it is, the case of a shift of the energy inside the gap.
    A term added together with a change of the basis or of the cell counts as a
    change of the state, since the density matrices cannot be compared. True
    also for a Hamiltonian without h.loop_matrices, from no loop or from an old
    file, and for a non-Hermitian one, whose levels are not compared.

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
    from ..chitk.chiAB import degenerate_tol
    level = degenerate_tol(h) # of a level at the Fermi energy
    shift = np.mean(e1-e0)
    if np.max(np.abs(e1-e0-shift))<=tol: # the same levels, or a rigid shift
        if abs(shift)<=tol: return True
        from ..chitk.kernelchern import fermi_occupations
        change = (fermi_occupations(e1,old.T,level)
                - fermi_occupations(e0,old.T,level))
        if np.max(np.abs(change))<=OCCUPATION_TOL: return True
    return same_density_matrix(new,old,level)


def require_loop_state(h):
    """Refuse a response dressed with the interaction that the loop of h
    recorded when h is not the state of that loop any more"""
    if getattr(h,"loop_matrices",None) is None: return
    if not is_loop_state(h):
        raise ValueError("this Hamiltonian was changed after its mean-field "
            "loop by a term that changes the occupied states, by another "
            "filling, or by a cut of its cell, so it is not self-consistent "
            "with the interaction that the loop recorded, and a response "
            "dressed with it is wrong: the Goldstone mode of a magnet is not "
            "at zero energy. Add the term before "
            "get_mean_field_hamiltonian, or converge the changed Hamiltonian "
            "again. To dress it as it is, set "
            "h.loop_matrices = None")
    if not h.non_hermitian: # the matrices of this basis, for the next call
        record_loop_matrices(h)
