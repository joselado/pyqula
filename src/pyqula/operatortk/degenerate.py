"""The value of an operator on the states of a degenerate level.

Inside a degenerate level the diagonalization returns an arbitrary
orthonormal basis, and the value of an operator on each state depends on
it: on the spinful honeycomb lattice every state had |<sx>|<0.99, while the
spin doublet holds the two states sx=+1 and sx=-1. Here the basis of every
degenerate level is fixed by the operators themselves, so that the result
depends only on the projector P of the level, that is, it is the same for
any rotation U(d) of the d states of the level:

- a linear operator O is diagonalized inside the level: the states become
  the eigenvectors of the Hermitian part of P O P, and their values its
  eigenvalues, the choice of degenerate perturbation theory. With several
  operators the first one fixes the basis, and each of the next ones only
  splits the states the previous ones left degenerate.
- an operator that is not linear and has a level_basis (the IPR) rotates
  the level to the basis that function returns, the maximally localized
  one for the IPR (localize below).
- any other non-linear operator (the velocity in 2d and 3d) leaves the
  level as it is. On a spin or Kramers doublet the projected velocity is
  proportional to the identity, so its value does not depend on the basis.

A sum over the states of a level (a DOS, a vev) of a linear operator is the
trace of P O, and does not change.
"""
import numpy as np
from scipy.linalg import expm


def level_tolerance(es,scale=1.):
    """Two energies closer than this are one degenerate level. scale is the
    energy scale of the Hamiltonian, topologytk.green.scaled_energy(h,1.),
    so that the levels are the same in any unit of energy. It cannot be read
    from es alone, since a flat level at zero has only rounding errors"""
    return 1e-8*max(scale,float(np.max(np.abs(es),initial=0.)))


def split(values,tol):
    """Groups of the indices of values (any order) that are within tol of
    each other, as runs of the sorted values"""
    values = np.asarray(values)
    order = np.argsort(values,kind="stable")
    groups = [[order[0]]] if len(order)>0 else []
    for (i,j) in zip(order[:-1],order[1:]):
        if values[j]-values[i]<tol: groups[-1].append(j)
        else: groups.append([j])
    return groups


def _apply_columns(op,V,k,e):
    """O V, the operator applied to every column of V"""
    if op.matrix is not None: return np.asarray(op.matrix@V)
    if op.columns and op.linear and not op.energy_dependent: # one call
        return np.asarray(op(V,k=k)).reshape(V.shape)
    if op.energy_dependent: # one B(k,e) for the whole level
        return np.asarray(op(V,k=k,e=e)).reshape(V.shape)
    return np.column_stack([np.asarray(op(V[:,j],k=k)).reshape(-1)
        for j in range(V.shape[1])])


def _diagonalize(op,V,k,e):
    """The basis of span(V) that diagonalizes the Hermitian part of
    V^dagger O V, and the groups of its columns with the same eigenvalue"""
    M = V.conj().T@_apply_columns(op,V,k,e)
    M = (M + M.conj().T)/2. # Re<v|O|v> is <v|(O+O^dagger)/2|v>
    w,U = np.linalg.eigh(M)
    return V@U, split(w,1e-8*max(1.,float(np.max(np.abs(w)))))


def site_density(W,nc=1):
    """The density on the sites of the state W, or of every column of W, whose
    nc components of each site are contiguous"""
    d = np.abs(np.asarray(W))**2
    return d.reshape((-1,nc)+d.shape[1:]).sum(axis=1)


def localize(V,nc=1,maxit=500,tol=1e-12,rtol=1e-10):
    """The maximally localized basis of the level spanned by the
    orthonormal columns of V: the rotation W = V U, with U unitary, that
    maximizes the summed IPR, sum_n sum_i rho_in^2, with rho_in the density of
    state n on site i, the sum over its nc components (site_density). This is
    the Pipek-Mezey criterion with one population per site.

    The ascent starts from the eigenbasis of P D P, with P = V V^dagger and
    D a fixed diagonal of generic weights, so the start, and the result,
    depend only on P and not on the basis V. Every step rotates the
    columns by exp(mu X), X the anti-Hermitian part of W^dagger G with
    G = 2 rho W, the density being the one of the site of each component, the
    steepest ascent on U(d), and mu is halved
    until the sum grows. On a 6-fold level of a honeycomb flake eight
    random starts reached the same maximum."""
    V = np.asarray(V)
    N,d = V.shape
    if d<2: return V
    D = 2. + np.cos(1.234567*np.arange(N)) # fixed, generic weights
    _,U = np.linalg.eigh(V.conj().T@(D[:,None]*V))
    W = (V@U).astype(np.complex128)
    F = np.sum(site_density(W,nc)**2)
    mu = 1.
    for it in range(maxit):
        G = 2.*np.repeat(site_density(W,nc),nc,axis=0)*W
        A = W.conj().T@G
        X = (A - A.conj().T)/2. # the gradient on U(d)
        g2 = float(np.sum(np.abs(X)**2))
        if g2<tol*tol: break # a maximum
        while True: # the step: halve it until the sum grows
            Wn = W@expm(mu*X)
            Fn = np.sum(site_density(Wn,nc)**2)
            if Fn>=F + 1e-4*mu*g2 or mu<1e-12: break
            mu /= 2.
        if Fn<=F: break # no step gains any more
        gain = Fn - F
        W,F = Wn,Fn
        if gain<=rtol*F: break # a flat direction of the maximum
        mu *= 2.
    return W


def resolve(ops,es,ws,k=None,levels=None,scale=1.):
    """The eigenvectors ws (columns) of the energies es, with every
    degenerate level rotated to the basis the operators ops (Operators or
    None) fix, see the module docstring. A level of one state is left as
    it is, so a spectrum with no degeneracy costs only the grouping.
    scale is the energy scale of the Hamiltonian, see level_tolerance.
    levels, the groups of column indices that are degenerate levels with
    orthonormal columns, replaces the grouping of the real energies es (a
    non-Hermitian Hamiltonian gives its own, see
    nonhermitiantk.bandstructure.orthonormal_levels)"""
    es = np.asarray(es)
    ops = [op for op in ops if op is not None]
    if len(ops)==0 or len(es)<2: return ws
    if levels is None: levels = split(es,level_tolerance(es,scale))
    levels = [list(l) for l in levels if len(l)>1]
    if len(levels)==0: return ws
    ws = np.array(ws,dtype=np.complex128) # a copy, rotations are complex
    for level in levels:
        e = float(np.real(np.mean(es[level]))) # energy of the level
        groups = [list(level)] # the states still degenerate
        for op in ops:
            new = []
            for g in groups:
                if len(g)<2: new.append(g) ; continue
                V = ws[:,g]
                if op.level_basis is not None: # its own basis, resolved
                    ws[:,g] = op.level_basis(V)
                    new += [[i] for i in g]
                elif op.linear: # diagonalized inside the level
                    W,sub = _diagonalize(op,V,k,e)
                    ws[:,g] = W
                    new += [[g[i] for i in s] for s in sub]
                else: new.append(g) # nothing fixes its basis
            groups = new
    return ws


def resolve_biorthogonal(ops,levels,R,L,k=None,es=None):
    """The biorthogonal analog of resolve, for a non-Hermitian Hamiltonian:
    R holds the right eigenvectors as columns and L = R^-1 the left ones as
    rows, so that the weight of state n is (L A R)_nn. Inside a degenerate
    level the d x d matrix L A R is diagonalized, L A R = U D U^-1, and the
    level is rotated to R U and U^-1 L: the weights become the eigenvalues
    D, which depend only on the level and not on the basis eig returned,
    and still add up to its trace. The first operator fixes the basis and
    the next ones split what is left, as in resolve. A non-linear operator
    has no biorthogonal weight and leaves the level as it is. Returns the
    rotated (R, L)"""
    ops = [op for op in ops if op is not None]
    R = np.array(R,dtype=np.complex128) ; L = np.array(L,dtype=np.complex128)
    for level in [list(l) for l in levels if len(l)>1]:
        e = None if es is None else float(np.real(np.mean(np.asarray(es)[level])))
        groups = [level]
        for op in ops:
            if not op.linear: continue
            new = []
            for g in groups:
                if len(g)<2: new.append(g) ; continue
                M = L[g,:]@_apply_columns(op,R[:,g],k,e)
                d,U = np.linalg.eig(M)
                if np.linalg.cond(U)>1e8: new.append(g) ; continue # defective
                R[:,g] = R[:,g]@U
                L[g,:] = np.linalg.inv(U)@L[g,:]
                tol = 1e-8*max(1.,float(np.max(np.abs(d))))
                for s in split(d.real,tol): # equal real parts, then imaginary
                    for t in split(d[s].imag,tol): new.append([g[s[i]] for i in t])
            groups = new
    return R,L
