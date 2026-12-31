# Linear-simplex (segment, triangle, tetrahedron) integration of the density
# of states and of the bulk Green's function, and its quantics tensor cross
# interpolation (QTCI) variant, in 2D and 3D for the DOS and in 2D for the
# LDOS.
#
# The band energies E_n(k) and the weights w_n(k) (one, an operator
# expectation value, or the projector u_n u_n^dagger) are interpolated
# linearly inside each simplex of a uniform mesh, and the resolvent
# 1/(z - E) is integrated over the simplex exactly. The mesh only has to
# resolve the smooth fields E and w, not the broadening, so the same mesh
# gives every energy at any delta, delta = 0 included for the DOS. This is
# the analytic tetrahedron method for complex energies of Ph. Lambin and
# J.-P. Vigneron, PRB 29, 3430 (1984), the same construction as
# conductivitytk/kubosimplex.py for the optical conductivity.
#
# The simplex average of phi(E(k)) with E linear in k is, by the
# Hermite-Genocchi formula, d! times the d-th divided difference over the
# vertex energies of the d-th antiderivative psi_d of phi. For
# phi(E) = 1/(z - E) and x = E - z,
#   psi_0 = -1/x,  psi_k = -x^(k-1)/(k-1)! (ln x - H_(k-1)),
# with H_m the harmonic number. Im x = -delta <= 0, so the principal
# logarithm is continuous along the real axis; at delta = 0 the imaginary
# part of x is a negative zero and ln x takes the lower side of the cut,
# which is the retarded limit, and -Im/pi gives the exact density of a
# linear function on a simplex (the tent in 2D).
#
# The divided differences are evaluated with a Newton table in which every
# cluster of nodes whose spread is small compared to its distance to z is
# replaced by its Taylor series, f[x_0..x_m] = sum_n f^(m+n)(c) h_n(x-c) /
# (m+n)!, with h_n the complete homogeneous symmetric polynomial. The
# criterion is relative to |c - z| and not to delta: the cancellation of a
# plain divided difference grows like (|x|/spread)^m, which matters for a
# nearly flat simplex far from resonance even when the spread is much
# larger than delta. The direct kernel of kubosimplex.py calls _dd as it
# is; its source kernel needs a rule independent of the energy and uses
# spread < delta with a longer series instead, and calls _dd per frequency
# for the simplices whose vertex form would cancel too much.
#
# The weights are averaged over the vertices of each simplex and over
# degenerate multiplets at each vertex, as in kubosimplex.py: a single
# w_n inside a degenerate multiplet depends on the basis eigh picks, the
# multiplet average does not. This holds because every weight is linear
# in the projector u_n u_n^dagger, so its sum over a multiplet is a trace:
# 1, <u_n|O|u_n>, the projector itself, and the site weight
# Re<u_n|P_i O|u_n> (|u_n|^2 on the site without an operator).
# Two levels that nearly touch at a vertex, as at a Dirac point opened by a
# small field, go continuously to that average (dostk/bandtouching.py).
import contextlib
import numpy as np
from numba import jit, prange

from .. import parallel
from ..kpointstk.kmesh import nk_per_direction,number_of_kpoints
from ..operatortk.degenerate import level_tolerance
from .bandsectors import BandSectors
from .bandtouching import neighbor_mean, average_levels


_rtol = 0.05 # a cluster is Taylor expanded when spread < _rtol*|c - z|
_nterms = 14 # largest order of that Taylor series
_fact = np.array([float(np.prod(np.arange(1,n+1))) for n in range(40)])
_harm = np.array([float(np.sum(1./np.arange(1,n+1))) for n in range(8)])


# ------------------------------------------------------------ the kernel

@jit(nopython=True,cache=True)
def _psi(k,x,harm,fact):
    """k-th antiderivative of 1/(z-E) in E, at x = E - z"""
    if x.real==0. and x.imag==0.: # only at delta = 0, on a vertex
        x = complex(0.,-1e-300) # the retarded side, psi_k(0) = 0 for k>1
    if k==0: return -1./x
    p = 1.+0j
    for i in range(k-1): p *= x
    return -p*(np.log(x)-harm[k-1])/fact[k-1]


@jit(nopython=True,cache=True)
def _deriv(K,j,x,harm,fact):
    """j-th derivative of psi_K at x, divided by j!"""
    if j<=K: return _psi(K-j,x,harm,fact)/fact[j]
    n = j-K # psi_0^(n) = n!/(z-E)^(n+1) = n! (-1/x)^(n+1)
    u = -1./x
    p = u
    for i in range(n): p *= u
    return p*fact[n]/fact[j]


@jit(nopython=True,cache=True)
def _taylor_dd(K,t,lo,hi,s,harm,fact,h):
    """divided difference of psi_K over the nodes t[lo..hi] + i s, as the
    Taylor series around their mean. h is work space of length >= the
    number of nodes, which holds h_n(y_1..y_i) for the current n"""
    m = hi-lo
    c = 0.
    for i in range(lo,hi+1): c += t[i]
    c /= (m+1)
    xc = complex(c,s)
    if t[hi]==t[lo]: # confluent nodes: the series stops at its first term
        return _deriv(K,m,xc,harm,fact)
    p = m+1
    for i in range(p): h[i] = 1. # h_0 = 1
    out = 0j
    u = -1./xc
    pw = 1.+0j # u^ip, raised as needed to u^(j-K+1) for j = m+n > K
    ip = 0
    small = 0
    hn = 1.
    for n in range(_nterms+1):
        if n>0: # h_n(y_1..y_i) = h_n(y_1..y_(i-1)) + y_i h_(n-1)(y_1..y_i)
            prev = 0.
            for i in range(p):
                prev = prev + (t[lo+i]-c)*h[i]
                h[i] = prev
            hn = h[p-1]
            if n==1: continue # h_1 vanishes for centered nodes
        j = m+n
        if j<=K: term = _deriv(K,j,xc,harm,fact)*hn
        else:
            while ip<j-K+1:
                pw *= u
                ip += 1
            term = pw*(fact[j-K]/fact[j]*hn)
        out += term
        if n>2: # stop after two negligible terms in a row
            if abs(term.real)+abs(term.imag)<1e-17*(abs(out.real)
                    +abs(out.imag)): small += 1
            else: small = 0
            if small==2: break
    return out


@jit(nopython=True,cache=True)
def _taylor_simplex(t,p,c,s,fact):
    """psi_(p-1)[t_0..t_(p-1)] as the series around the mean c, the common
    case of a simplex far from resonance, written out: with u = 1/(z-c),
    (p-1)! psi_(p-1)[...] = sum_n (p-1)! n!/(p-1+n)! h_n(t-c) u^(n+1)"""
    if t[p-1]==t[0]: return 1./(complex(-c,-s))/fact[p-1]
    u = 1./complex(-c,-s)
    y0 = t[0]-c; y1 = t[1]-c
    y2 = t[2]-c if p>2 else 0.
    y3 = t[3]-c if p>3 else 0.
    h0 = 1.; h1 = 1.; h2 = 1.; h3 = 1. # h_n(y_0..y_i), i = 0..3
    pw = u
    out = u/fact[p-1]
    small = 0
    for n in range(1,_nterms+1):
        h0 = y0*h0
        h1 = h0 + y1*h1
        h2 = h1 + y2*h2
        h3 = h2 + y3*h3
        pw = pw*u
        if n==1: continue # h_1 vanishes for centered nodes
        hn = h1 if p==2 else (h2 if p==3 else h3)
        term = pw*(fact[n]/fact[p-1+n]*hn)
        out += term
        if n>2: # stop after two negligible terms in a row
            if abs(term.real)+abs(term.imag)<1e-17*(abs(out.real)
                    +abs(out.imag)): small += 1
            else: small = 0
            if small==2: break
    return out


@jit(nopython=True,cache=True)
def _close(sp,c,s):
    """whether a cluster of spread sp around c is Taylor expanded"""
    return sp*sp<=_rtol*_rtol*(c*c+s*s)


@jit(nopython=True,cache=True)
def _dd(K,t,p,s,harm,fact,h,d):
    """divided difference psi_K[t_0+is,...,t_(p-1)+is] for sorted real
    parts t, robust against confluent and nearly confluent nodes"""
    if p==1: return _psi(K,complex(t[0],s),harm,fact)
    c = 0.
    for i in range(p): c += t[i]
    if _close(t[p-1]-t[0],c/p,s): # the whole simplex at once
        if K==p-1: return _taylor_simplex(t,p,c/p,s,fact)
        return _taylor_dd(K,t,0,p-1,s,harm,fact,h)
    for i in range(p): d[i] = _psi(K,complex(t[i],s),harm,fact)
    for m in range(1,p): # Newton table, in place
        for i in range(p-m):
            sp = t[i+m]-t[i]
            cc = 0.
            for j in range(i,i+m+1): cc += t[j]
            if _close(sp,cc/(m+1),s):
                d[i] = _taylor_dd(K,t,i,i+m,s,harm,fact,h)
            else: d[i] = (d[i+1]-d[i])/sp
    return d[0]


@jit(nopython=True,cache=True)
def _sort_small(t,p):
    """insertion sort of the first p entries"""
    for i in range(1,p):
        v = t[i]
        j = i-1
        while j>=0 and t[j]>v:
            t[j+1] = t[j]
            j -= 1
        t[j+1] = v


@jit(nopython=True,cache=True)
def _simplex_average(es,sim,it,n,E,s,t,harm,fact,h,d,tol):
    """average of 1/(E+i delta - E_n(k)) over simplex it, s = -delta"""
    p = sim.shape[1]
    for v in range(p):
        t[v] = es[sim[it,v],n]-E
        if abs(t[v])<=tol: t[v] = 0. # on the vertex, to rounding
    _sort_small(t,p)
    return fact[p-1]*_dd(p-1,t,p,s,harm,fact,h,d)


@jit(nopython=True,parallel=True,cache=True)
def _vertex_resolvent(sim,esT,energies,delta,nrep,harm,fact):
    """A[n,ie,r,k], the sum over the simplices that have the mesh point k
    as a vertex of the exact simplex average of 1/(E_ie + i delta - E_n),
    from the band energies esT[n,k] (one row per band). The simplices are
    cut in nrep slices and r is the slice, so the sum over r is the sum
    over all the simplices.

    The sum over simplices of the vertex-averaged weight times that average
    is sum_(k,n) A[n,ie,k] W[k,n,c] / p, so the weights enter through one
    matrix product, once per mesh point and not once per vertex of every
    simplex at every energy. Each parallel task owns one band, one energy
    and one slice, and adds into its own row of mesh points, so no two
    tasks write the same entry"""
    ns = sim.shape[0]
    p = sim.shape[1]
    nb = esT.shape[0]
    nkp = esT.shape[1]
    ne = energies.shape[0]
    s = -delta
    A = np.zeros((nb,ne,nrep,nkp),dtype=np.complex128)
    for task in prange(nb*ne*nrep): # bands, energies and slices
        n = task//(ne*nrep)
        ie = (task//nrep)%ne
        r = task%nrep
        E = energies[ie]
        e = esT[n]
        acc = A[n,ie,r]
        t = np.zeros(p+1)
        h = np.zeros(_nterms+1)
        d = np.zeros(p+1,dtype=np.complex128)
        for it in range((r*ns)//nrep,((r+1)*ns)//nrep): # simplices
            for v in range(p): t[v] = e[sim[it,v]]-E
            _sort_small(t,p)
            a = fact[p-1]*_dd(p-1,t,p,s,harm,fact,h,d) # simplex average
            for v in range(p): acc[sim[it,v]] += a
    return A


_block = 2**22 # complex numbers in one block of A, 64 MB


def _vertex_resolvent_blocks(sim,esT,energies,delta):
    """the vertex resolvent A[n,ie,k] of _vertex_resolvent, one block of
    energies at a time: yields (slice of the energies, A of that slice).
    A block holds near _block numbers, and at least one energy. When a
    block has fewer bands times energies than there are threads, the
    simplices are cut in slices so that every thread has a task; the
    kernel then holds one row of mesh points per thread"""
    import numba
    nb,nkp = esT.shape
    ne = len(energies)
    size = max(1,min(ne,_block//(nkp*nb))) # energies per block
    for i in range(0,ne,size):
        b = slice(i,min(ne,i+size))
        nrep = max(1,numba.get_num_threads()//(nb*(b.stop-b.start)))
        A = _vertex_resolvent(sim,esT,energies[b],float(delta),nrep,
                _harm,_fact)
        yield b,(A.sum(axis=2) if nrep>1 else A[:,:,0])


@jit(nopython=True,parallel=True,cache=True)
def _simplex_dos0(sim,es,W,energies,nchunk,scale,harm,fact):
    """the delta = 0 limit of -Im/pi of simplex_sum, for sorted energies.
    A simplex only contributes at the energies between its lowest and its
    highest vertex, which are found by bisection, so the cost is set by the
    number of simplices and not by their product with the energies. scale is
    the energy scale of the Hamiltonian, for the rounding of the energies"""
    ns = sim.shape[0]
    p = sim.shape[1]
    nb = es.shape[1]
    nc = W.shape[2]
    ne = energies.shape[0]
    out = np.zeros((nchunk,ne,nc),dtype=np.float64)
    size = (ns+nchunk-1)//nchunk
    tol = 1e-12*(scale+np.max(np.abs(es))) # rounding of a band energy
    for ic in prange(nchunk): # parallel loop over chunks of simplices
        t = np.zeros(p+1)
        h = np.zeros(_nterms+1)
        d = np.zeros(p+1,dtype=np.complex128)
        for it in range(ic*size,min(ns,(ic+1)*size)):
            for n in range(nb):
                emin = es[sim[it,0],n]
                emax = emin
                for v in range(1,p):
                    e = es[sim[it,v],n]
                    if e<emin: emin = e
                    if e>emax: emax = e
                i0 = np.searchsorted(energies,emin-tol)
                i1 = np.searchsorted(energies,emax+tol,side="right")
                # a flat simplex (to rounding) is a delta function in
                # energy, which no grid point resolves. Below 2 tol all its
                # vertices can be put on E, and the average divides by zero
                if i1<=i0 or emax-emin<=4.*tol: continue
                wbar = np.zeros(nc,dtype=np.float64)
                for c in range(nc):
                    for v in range(p): wbar[c] += W[sim[it,v],n,c].real
                for ie in range(i0,i1):
                    a = _simplex_average(es,sim,it,n,energies[ie],-0.,t,
                            harm,fact,h,d,tol)
                    for c in range(nc): out[ic,ie,c] += -a.imag*wbar[c]/p
    return out.sum(axis=0)/np.pi


# ------------------------------------------------------------ meshes

def simplices(dim,nk):
    """Simplices of the periodic uniform mesh of klist.kmesh (row-major
    vertex indices) and the volume fraction of the Brillouin zone that each
    one covers, for nk one number or one per direction: segments in 1D, two
    triangles per cell of the mesh in 2D, and in 3D the six tetrahedra of
    each cell that share its main diagonal"""
    if dim in (1,2):
        from ..conductivitytk.kubosimplex import simplices as sim12
        return sim12(dim,nk)
    if dim!=3:
        raise ValueError("the simplex integration needs a dimensionality of "
                "1, 2 or 3, got "+str(dim))
    return _tetrahedra(nk),1./(6*number_of_kpoints(nk,3))


def _tetrahedra(nk):
    """the vertex indices of the six tetrahedra of every cell of the mesh,
    ordered by permutation first: tetrahedron perm*ncells + cell goes from
    the corner 000 of the cell to 111 along the axes in the order perm. The
    array is filled in place, so the peak memory is the array and a few
    index vectors, not three copies of it"""
    import itertools
    n1,n2,n3 = nk_per_direction(nk,3)
    nc = n1*n2*n3
    cube = np.arange(nc,dtype=np.int64) # row-major index of the corner 000
    # part of the row-major index along each axis, at the corner (0) and
    # one step further (1), periodic
    part = []
    for n,stride in ((n1,n2*n3),(n2,n3),(n3,1)):
        x = (cube//stride)%n
        part.append((x*stride,((x+1)%n)*stride))
    out = np.empty((6*nc,4),dtype=np.int64)
    for ip,perm in enumerate(itertools.permutations(range(3))):
        rows = out[ip*nc:(ip+1)*nc]
        rows[:,0] = cube
        v = [0,0,0]
        for iv,ax in enumerate(perm): # path 000 -> 111
            v[ax] = 1
            rows[:,iv+1] = part[0][v[0]] + part[1][v[1]] + part[2][v[2]]
    return out


def uniform_mesh(dim,nk):
    """the uniform mesh of klist.kmesh(dim,nk=nk), in the same row-major
    order, built with numpy instead of a Python loop over the points. nk is
    one number or one per direction"""
    grids = np.meshgrid(*[np.arange(n)/n for n in nk_per_direction(nk,dim)],
            indexing="ij")
    ks = np.zeros((number_of_kpoints(nk,dim),3))
    for i in range(dim): ks[:,i] = grids[i].ravel()
    return ks


def closed_mesh(dim,nk):
    """The cells of the uniform mesh with their own corners, for a field
    that is not periodic over the Brillouin zone, such as an unfolding
    projector. It is the pair of simplices(dim,nk), with the vertices as
    indices into a mesh of nk+1 points per direction, both ends of the zone
    included"""
    ns = nk_per_direction(nk,dim)
    ms = [n+1 for n in ns]
    sim = simplices(dim,ms)[0] # one block over the cells per simplex of a cell
    corner = np.array(np.unravel_index(np.arange(np.prod(ms)),ms))
    inside = np.all(corner.T<ns,axis=1) # the cells that do not go around
    sim = sim[np.tile(inside,len(sim)//len(inside))]
    return sim,1./len(sim)



# ------------------------------------------------------------ fields

def _hk_batch(hkgen,ks):
    """Bloch Hamiltonians at every k of ks, as one contraction over the
    Bloch phases when the generator carries its hoppings"""
    data = getattr(hkgen,"bloch_data",None)
    if data is None:
        from ..htk.eigenvectors import hk_matrix_batch
        return hk_matrix_batch(hkgen,ks)
    ms,ds = data
    dim = ds.shape[1]
    ph = np.exp(2j*np.pi*(np.asarray(ks,dtype=np.float64)[:,:dim]@ds.T))
    return np.einsum("kh,hij->kij",ph,ms,optimize=True)


@jit(nopython=True,parallel=True,cache=True)
def _multiplet_average(es,W,tol):
    """replace W[k,n,:] by its average over the degenerate multiplet of n"""
    nk = es.shape[0]
    nb = es.shape[1]
    nc = W.shape[2]
    for ik in prange(nk):
        i = 0
        while i<nb:
            j = i+1
            while j<nb and es[ik,j]-es[ik,j-1]<tol: j += 1
            if j-i>1:
                for c in range(nc):
                    acc = 0j
                    for m in range(i,j): acc += W[ik,m,c]
                    for m in range(i,j): W[ik,m,c] = acc/(j-i)
            i = j


def _degeneracy_tol(es,scale=1.):
    """Two bands closer than this are one multiplet, see
    operatortk.degenerate.level_tolerance"""
    return level_tolerance(es,scale)


class _Fields():
    """Diagonalizes H(k) on batches of k-points and returns the band
    energies es[k,n] and the weights W[k,n,c] the simplex sum needs:
    kind="dos" gives W = 1, kind="operator" the multiplet-averaged
    <u_n|O|u_n>, and kind="site" the multiplet-averaged density of u_n on
    each site, its spin and Nambu components summed, or with an operator
    the local matrix element Re<u_n|P_i O|u_n>, which sums over the sites
    to <u_n|O|u_n>. kind="green" returns the eigenvectors U[k,i,n] in
    place of W, n times smaller than the band projectors, and
    green_triangle averages over the multiplets on the resolvent instead.
    ndiag counts the diagonalizations.

    The bands are ordered by energy inside each sector of H that never mixes
    with the others (dostk/bandsectors.py), one sector after the other. Bands
    of two sectors cross, and the linear interpolation then follows each one
    through the crossing"""
    def __init__(self,h,kind="dos",operator=None,batch=2**15):
        from ..check import require_hermitian
        require_hermitian(h,"the simplex integration ('triangle', 'qtci')")
        if h.is_sparse: h = h.get_dense()
        self.bands = BandSectors(h)
        self.hkgen,self.scale = self.bands.hkgen,self.bands.scale
        self.kind = kind
        self.ndiag = 0
        self.op = None
        self.corners = None # of the cells of the mesh, see mesh
        self.near = None # the levels around each corner, see mesh_average
        n = h.intra.shape[0]
        # keep the Bloch matrices and the eigenvectors of one batch, n^2
        # per k-point each, near 2^22 complex numbers (64 MB)
        self.batch = max(1,min(batch,2**22//(n*n)))
        if kind=="site": # orbital -> site, the resummation of the LDOS maps
            from ..increase_hilbert import full2profile
            iden = np.identity(n)
            self.sites = np.array([full2profile(h,iden[i]) for i in range(n)],
                    dtype=np.float64) # (orbitals, sites)
            batch = max(1,min(batch,2**22//(n*self.sites.shape[1]+1)))
            self.batch = batch # keep the batch of densities small
        if operator is not None and kind in ("operator","site"):
            from .. import algebra
            self.op = np.asarray(algebra.todense(
                h.get_operator(operator).get_matrix()),dtype=np.complex128)
            if self.op.shape!=h.intra.shape:
                raise ValueError("the operator of the simplex DOS must be a "
                        "matrix of the size of the Hamiltonian, "
                        +str(h.intra.shape)+", got "+str(self.op.shape))
    def mesh(self,nk):
        """the corners of the cells of the uniform mesh of nk points per
        direction, and the pair of simplices(dim,nk) on them"""
        self.corners = self.bands.corners(nk)
        return self.corners.ks,self.corners.simplices
    def multiplet_average(self,es,W):
        """average W[k,n,:] over the degenerate multiplets, in place. Two
        sectors at one energy do not mix, so each one is averaged alone"""
        tol = _degeneracy_tol(es,self.scale)
        for b in self.bands.blocks: _multiplet_average(es[:,b],W[:,b],tol)
    def mesh_average(self,es,W):
        """multiplet_average for the bands es and the weights W of all the
        corners of mesh(nk), which also reduces the difference between
        two levels of one sector that nearly touch (dostk/bandtouching.py)"""
        if self.near is None:
            self.near = self.corners.to_corners(neighbor_mean(
                self.corners.simplices[0],es,self.corners))
        tol = _degeneracy_tol(es,self.scale)
        for b in self.bands.blocks:
            if b.stop-b.start==1: continue
            Wb = np.ascontiguousarray(W[:,b])
            average_levels(es[:,b],self.near[:,b],Wb,tol)
            W[:,b] = Wb
    def __call__(self,ks,average=True):
        """(es,W) at the k-points ks. average=False leaves the weights of each
        state to mesh_average, which takes the whole mesh"""
        ks = np.asarray(ks,dtype=np.float64)
        parallel.set_num_threads()
        ess = Ws = None # filled batch by batch, never concatenated
        for i0 in range(0,len(ks),self.batch):
            es,U = self.bands.diagonalize(ks[i0:i0+self.batch],
                    vectors=self.kind!="dos")
            if self.kind=="dos":
                W = np.ones((es.shape[0],es.shape[1],1),dtype=np.complex128)
            elif self.kind=="operator":
                w = np.einsum("kin,ij,kjn->kn",U.conj(),self.op,U,
                        optimize=True).real
                W = w[:,:,None].astype(np.complex128)
            elif self.kind=="site": # density on each site
                if self.op is None: # |u_n(a)|^2, (k,orbital,band)
                    rho = (U.real**2 + U.imag**2)
                else: # the local element Re[conj(u_n(a)) (O u_n)(a)]
                    rho = (U.conj()*np.matmul(self.op,U)).real
                W = np.einsum("kin,ic->knc",rho,self.sites,
                        optimize=True).astype(np.complex128)
            else: W = U # the eigenvectors, (k,orbital,band)
            if average and self.kind in ("operator","site"):
                self.multiplet_average(es,W)
            if ess is None:
                ess = np.empty((len(ks),)+es.shape[1:],dtype=es.dtype)
                Ws = np.empty((len(ks),)+W.shape[1:],dtype=W.dtype)
            ess[i0:i0+len(es)] = es; Ws[i0:i0+len(es)] = W
        self.ndiag += len(ks)
        return ess,Ws


# ------------------------------------------------------------ integration

def simplex_sum(dim,nk,es,W,energies,delta,simplex_mesh=None):
    """sum_n int dk wbar_n(k)/(E + i delta - E_n(k)) over the Brillouin
    zone (normalized to one), from the fields on the uniform nk^dim mesh,
    at every energy: a (len(energies),nc) complex array. simplex_mesh: None
    for simplices(dim,nk), or the pair that belongs to the k-points of the
    fields (BandSectors.mesh)"""
    sim,frac = simplices(dim,nk) if simplex_mesh is None else simplex_mesh
    esT = np.ascontiguousarray(np.transpose(es)) # one row per band
    energies = np.asarray(energies,dtype=np.float64)
    out = np.zeros((len(energies),W.shape[2]),dtype=np.complex128)
    parallel.set_num_threads()
    for b,A in _vertex_resolvent_blocks(sim,esT,energies,delta):
        for n in range(len(esT)): # A[n] is (energies, mesh points)
            out[b] += A[n] @ W[:,n,:]
    return out*(frac/sim.shape[1])


def simplex_dos_from_fields(dim,nk,es,W,energies,delta,scale=1.,
        simplex_mesh=None):
    """the (projected) density of states from the fields on the mesh"""
    return simplex_channels_from_fields(dim,nk,es,W,energies,delta,
            scale,simplex_mesh)[:,0]


def simplex_channels_from_fields(dim,nk,es,W,energies,delta,scale=1.,
        simplex_mesh=None):
    """the density of states of every channel c of the real weights
    W[k,n,c] (a site of the LDOS, or the one channel of the DOS), from the
    fields on the mesh: a (len(energies),nc) real array. scale is the energy
    scale of the Hamiltonian, topologytk.green.scaled_energy(h,1.), and
    simplex_mesh as in simplex_sum"""
    energies = np.asarray(energies,dtype=np.float64)
    if delta>0.:
        return -simplex_sum(dim,nk,es,W,energies,delta,
                simplex_mesh).imag/np.pi
    sim,frac = simplices(dim,nk) if simplex_mesh is None else simplex_mesh
    order = np.argsort(energies)
    parallel.set_num_threads()
    import numba
    nchunk = 8*numba.get_num_threads()
    out = _simplex_dos0(sim,np.ascontiguousarray(es),np.ascontiguousarray(W),
            energies[order],nchunk,float(scale),_harm,_fact)*frac
    res = np.zeros((len(energies),W.shape[2]))
    res[order] = out
    return res


def check_broadening(delta):
    if delta is None or not delta>=0.:
        raise ValueError("the simplex DOS needs a broadening delta >= 0 "
                "(delta=0 is the exact limit), got delta="+str(delta))


def _mesh_kind(operator):
    return "dos" if operator is None else "operator"


def dos_triangle(h,energies,nk=100,delta=0.,operator=None):
    """Density of states with the linear simplex integration on the uniform
    nk^d mesh (segments, triangles or tetrahedra), returned as
    (energies, dos); dos_triangle_counted also returns the number of
    diagonalizations.

    The result is the exact DOS of the linearly interpolated bands,
    broadened by a Lorentzian of width delta (delta=0 is the exact
    limit). Three limits of that interpolation are worth knowing:
    - a flat simplex (all vertices at one energy) is a delta function in
      energy. At delta=0 it is dropped, since no grid point resolves it;
      at small finite delta it is a spike of weight 1/(2 nk^2) per
      triangle. They appear when a straight constant-energy line runs
      along the mesh, as the van Hove lines of graphene do for an even
      nk, and around a K point at the centroid of a triangle (3 does not
      divide nk). An odd nk divisible by 3 avoids both in graphene.
    - bands that a symmetry keeps from mixing at every k, as the folded bands
      of a supercell, are followed through their crossings (see
      dostk/bandsectors.py). The others are ordered by energy at each k, so
      where they touch, at a Dirac point or a nodal line, the interpolation
      has a kink inside the triangles. So does a folded cell with a coupling
      of the folded bands above 1e-6 of the hopping and below v/nk. This
      gives an error in a window of width of order v/nk around the crossing
      energy, which shrinks as nk grows.
    - in 1D the pointwise error is first order in 1/nk, in 2D and 3D it
      is close to second order away from van Hove singularities."""
    return dos_triangle_counted(h,energies,nk=nk,delta=delta,
            operator=operator)[0:2]


def dos_triangle_counted(h,energies,nk=100,delta=0.,operator=None):
    check_broadening(delta)
    dim = h.dimensionality
    if dim not in (1,2,3):
        raise ValueError("the simplex DOS needs a periodic Hamiltonian of "
                "dimensionality 1, 2 or 3, got "+str(dim))
    fields = _Fields(h,kind=_mesh_kind(operator),operator=operator)
    ks,smesh = fields.mesh(nk)
    es,W = fields(ks,average=False)
    if operator is not None: fields.mesh_average(es,W)
    energies = np.asarray(energies,dtype=np.float64)
    ds = simplex_dos_from_fields(dim,nk,es,W,energies,delta,
            fields.scale,smesh)
    return energies,ds,fields.ndiag


# ------------------------------------------------------------ qtci

# The DOS runs one interpolation per field (qtci_fields), the LDOS one
# interpolation of all the fields at once, with the field index as an extra
# tensor site (qtci_stacked_fields). The stacked form needs fewer
# diagonalizations when the fields are few, but its rank grows with their
# number: it was twice as fast as one per field for the 72 fields of the
# LDOS of an 8-band supercell, and about half as fast for the 32 band
# energies of a 32-band supercell, see future_development/qtci_dos_green.md
#
#
# The tolerance of an interpolation is relative to the largest value of
# what it interpolates, so the result should not depend on the zero or on
# the unit of energy. In both routes the band energies are the centred
# fields: each band is measured from the middle of its own range on the
# coarse scan, so its tolerance is relative to its width and not to its
# position, and a flat band is recognized as a constant. In the LDOS the
# band energies are also one family, divided by the largest of them, since
# they share the interpolation with the site weights, which have no unit
# and are left as they are.
from ..qtcitk.meshfields import qtci_fields,mesh_exponent
from ..qtcitk.meshfields import qtci_stacked_fields,stacked_maxbonddim


def _with_both_ends(mesh,periodic,evaluate,dim,R,vals):
    """(values, simplices) of the reconstructed 2^R mesh, with mesh(nk) the
    function that gives its points and its simplices. When periodic is False
    (BandSectors.periodic), the points at the end of
    the zone are added, diagonalized one by one: they are a line of the mesh
    per direction in 2D and a plane in 3D"""
    ks,smesh = mesh(2**R)
    if periodic: return vals,smesh
    end = np.any(ks[:,:dim]>1.-2.**(-R-1),axis=1)
    out = np.empty((len(ks),vals.shape[1]),dtype=vals.dtype)
    out[~end] = vals
    out[end] = evaluate(ks[end])
    return out,smesh


def dos_qtci_counted(h,energies,nk=128,delta=0.,operator=None,
        tolerance=1e-6,ordering=None):
    """Density of states with the triangle integration on a 2^R x 2^R mesh
    in 2D, the tetrahedron integration on a 2^R x 2^R x 2^R mesh in 3D (nk
    rounded up to a power of two), with the band energies (and the
    weights, with an operator) reconstructed from a QTCI of each field
    instead of computed at every point. The tolerance is relative to the
    largest value of each field, with each band energy measured from the
    middle of its own range on a coarse scan: it is then relative to the
    width of the band, whatever the position of the band and whatever
    constant is added to the onsite energies. A flat band is a constant
    and is not interpolated. ordering is the bit ordering of the quantics
    mesh, see qtcitk.meshfields"""
    check_broadening(delta)
    dim = h.dimensionality
    if dim not in (2,3):
        raise NotImplementedError("the qtci integration of the DOS is only "
                "implemented in 2D and 3D, got dimensionality "
                +str(dim)+"; use integration='triangle'")
    R = mesh_exponent(nk,dim)
    fields = _Fields(h,kind=_mesh_kind(operator),operator=operator)
    nb = h.intra.shape[0]
    def evaluate(ks):
        es,W = fields(ks)
        if operator is None: return es
        return np.concatenate([es,W[:,:,0].real],axis=1)
    nf = nb if operator is None else 2*nb
    vals,ncalls,ranks = qtci_fields(evaluate,R,nf,tolerance=tolerance,
            dim=dim,ordering=ordering,centred=np.arange(nb))
    vals,smesh = _with_both_ends(fields.mesh,fields.bands.periodic,evaluate,
            dim,R,vals)
    es = np.ascontiguousarray(vals[:,:nb])
    if operator is None: W = np.ones((len(es),nb,1),dtype=np.complex128)
    else:
        W = vals[:,nb:,None].astype(np.complex128)
        fields.mesh_average(es,W)
    energies = np.asarray(energies,dtype=np.float64)
    ds = simplex_dos_from_fields(dim,2**R,es,W,energies,delta,
            fields.scale,smesh)
    return energies,ds,fields.ndiag,ranks


def dos_qtci(h,energies,nk=128,delta=0.,operator=None,tolerance=1e-6):
    return dos_qtci_counted(h,energies,nk=nk,delta=delta,operator=operator,
            tolerance=tolerance)[0:2]


# ------------------------------------------------------------ local DOS

def ldos_triangle_counted(h,energies,nk=100,delta=0.,operator=None):
    """Local density of states of every site of the unit cell, its spin and
    Nambu components summed, from the simplex integration on the uniform
    nk^d mesh, at every energy: (energies, ldos, ndiag, mesh) with ldos a
    (len(energies),nsites) array and mesh the (dim, nk, band energies,
    energy scale, simplices) that dos_from_band_mesh takes. The weight of band n on
    site i is the multiplet-averaged sum of |u_n,a|^2 over the orbitals a
    of site i, or with an operator of the local matrix element Re[conj(u_n,a) (O u_n)_a]
    (the convention of every mode of ldos.get_ldos). One diagonalization
    of the mesh gives every site and every energy, and the sum over sites
    is the triangle DOS to rounding, or with an operator the triangle DOS
    weighted by <u_n|O|u_n>"""
    check_broadening(delta)
    dim = h.dimensionality
    if dim not in (1,2,3):
        raise ValueError("the simplex LDOS needs a periodic Hamiltonian of "
                "dimensionality 1, 2 or 3, got "+str(dim))
    fields = _Fields(h,kind="site",operator=operator)
    ks,smesh = fields.mesh(nk)
    es,W = fields(ks,average=False)
    fields.mesh_average(es,W)
    energies = np.asarray(energies,dtype=np.float64)
    ds = simplex_channels_from_fields(dim,nk,es,W,energies,delta,
            fields.scale,smesh)
    return energies,ds,fields.ndiag,(dim,nk,es,fields.scale,smesh)


def ldos_qtci_counted(h,energies,nk=128,delta=0.,operator=None,
        tolerance=1e-6):
    """The local DOS of ldos_triangle_counted on a 2^R x 2^R mesh (nk
    rounded up to a power of two), with the band energies and the weight of
    every band on every site reconstructed from one QTCI of all the fields
    at once, in 2D. The tolerance of that interpolation is relative to
    the largest value it meets, so the band energies enter it without a
    zero and without a unit: each band is measured from the middle of its
    own range on a coarse scan, and all of them are divided by the largest
    of these values. A constant shift of every onsite energy and a change
    of the unit of energy then do not move the tolerance. The weights have
    no unit and enter as they are, so weights that vanish up to rounding
    (the sz weights without magnetism) stay rounding noise and cost
    nothing"""
    check_broadening(delta)
    if h.dimensionality!=2:
        raise NotImplementedError("the qtci integration of the LDOS is only "
                "implemented in 2D, not in "+str(h.dimensionality)+"D; use "
                "integration='triangle'")
    R = mesh_exponent(nk,2)
    fields = _Fields(h,kind="site",operator=operator)
    nb = h.intra.shape[0]
    ns = fields.sites.shape[1]
    def evaluate(ks):
        es,W = fields(ks)
        return np.concatenate([es,W.real.reshape(len(es),nb*ns)],axis=1)
    bands = np.arange(nb) # the band energies, the first nb fields
    vals,ncalls,ranks = qtci_stacked_fields(evaluate,R,nb*(1+ns),
            tolerance=tolerance,maxbonddim=stacked_maxbonddim,
            centred=bands,families=[bands])
    vals,smesh = _with_both_ends(fields.mesh,fields.bands.periodic,evaluate,
            2,R,vals)
    es = np.ascontiguousarray(vals[:,:nb])
    W = np.ascontiguousarray(vals[:,nb:].reshape(len(es),nb,ns)
            ).astype(np.complex128)
    fields.mesh_average(es,W)
    energies = np.asarray(energies,dtype=np.float64)
    ds = simplex_channels_from_fields(2,2**R,es,W,energies,delta,
            fields.scale,smesh)
    return energies,ds,fields.ndiag,(2,2**R,es,fields.scale,smesh)


def dos_from_band_mesh(mesh,energies,delta):
    """the DOS from the band energies a simplex LDOS call already has, the
    mesh tuple it returns, with no new diagonalization"""
    dim,nk,es,scale,smesh = mesh
    W = np.ones((es.shape[0],es.shape[1],1),dtype=np.complex128)
    return simplex_dos_from_fields(dim,nk,es,W,energies,delta,scale,smesh)


# ------------------------------------------------------------ Green's function

def green_triangle(h,energies,nk=100,delta=None):
    """Bulk Green's function of the unit cell, (1/N) sum_k (z - H_k)^-1 with
    z = E + i delta, from the simplex integration of the multiplet-averaged
    band projectors on the uniform nk^d mesh, at every energy: a
    (len(energies),n,n) array. One diagonalization of the mesh serves every
    energy. delta is by default 0.01 times the largest hopping of h.

    The mesh keeps the eigenvectors, n^2 numbers per k-point, and not the
    projectors, n^3. The sum over a multiplet M of A_n P_n, with P_n the
    projector averaged over M, is the sum of P_n times A_n averaged over
    M, so the average is taken on the vertex resolvent A, and the sum over
    the mesh is one matrix product per energy (_green_from_mesh), without
    the projectors.

    Inside a block "with keep_green_mesh():" the mesh and the Green's
    function of every energy are kept between the calls (see
    _green_store)"""
    if delta is None:
        from ..topologytk.green import scaled_energy
        delta = scaled_energy(h,1e-2)
    if not delta>0.:
        raise ValueError("the simplex Green's function needs a positive "
                "broadening delta, got delta="+str(delta)+"; at delta=0 "
                "its real part has logarithmic divergences")
    dim = h.dimensionality
    if dim not in (1,2,3):
        raise ValueError("the simplex Green's function needs a periodic "
                "Hamiltonian of dimensionality 1, 2 or 3, got "+str(dim))
    energies = np.atleast_1d(np.asarray(energies,dtype=np.float64))
    if _green_store is None: # nothing is kept between calls
        return _green_from_mesh(_GreenMesh(h,nk),energies,delta)
    mesh = _kept_green_mesh(h,nk)
    keys = [(float(e),float(delta)) for e in energies]
    new = sorted(set(k for k in keys if k not in mesh.g))
    if new: # one call of the kernel for the energies not seen yet
        gs = _green_from_mesh(mesh,np.array([k[0] for k in new]),delta)
        for k,gk in zip(new,gs): mesh.g[k] = gk
    return np.array([mesh.g[k] for k in keys])


class _GreenMesh():
    """The mesh of green_triangle: band energies es[k,n], eigenvectors
    U[k,i,n], the simplices and the volume of each one"""
    def __init__(self,h,nk):
        dim = h.dimensionality
        self.nk,self.dim = nk_per_direction(nk,dim),dim
        fields = _Fields(h,kind="green")
        self.bloch = getattr(fields.hkgen,"bloch_data",None)
        ks,(self.sim,self.frac) = fields.mesh(nk)
        self.es,self.U = fields(ks) # U[k,i,n]
        self.average = fields.mesh_average
        self.esT = np.ascontiguousarray(np.transpose(self.es)) # row per band
        self.g = dict() # {(energy,delta): G}, filled inside keep_green_mesh


def _green_from_mesh(mesh,energies,delta):
    """green_triangle at every energy of energies, on a diagonalized mesh.

    G = sum_(k,n) A[k,n] u_n(k) u_n(k)^dagger is one matrix product per
    energy, (U A) U^dagger with U the eigenvectors of a chunk of the mesh
    laid out as an (n, k-points times bands) matrix. Building the projectors
    u u^dagger of every k-point first, n times more numbers than the
    eigenvectors, took 85 to 90% of a point on a 32-orbital cell"""
    es,U,sim = mesh.es,mesh.U,mesh.sim
    nkp,n,nb = U.shape
    g = np.zeros((len(energies),n,n),dtype=np.complex128)
    chunk = max(1,_block//(nb*n)) # k-points per chunk of eigenvectors
    parallel.set_num_threads()
    for b,A in _vertex_resolvent_blocks(sim,mesh.esT,energies,delta):
        A = np.ascontiguousarray(np.transpose(A,(2,0,1))) # A[k,n,ie]
        mesh.average(es,A) # in place of averaging the projectors
        for k0 in range(0,nkp,chunk):
            # U[i,(k,n)] of this chunk, a copy of the chunk only
            Ut = np.ascontiguousarray(np.transpose(U[k0:k0+chunk],
                    (1,0,2))).reshape(n,-1)
            Ud = Ut.conj().T
            Ac = A[k0:k0+chunk].reshape(-1,A.shape[2]) # A[(k,n),ie]
            for ie in range(Ac.shape[1]):
                g[b.start+ie] += (Ut*Ac[:,ie]) @ Ud
    g *= mesh.frac/sim.shape[1]
    return g


# The density-matrix contour of an embedding (embeddingtk/embedded.get_dm)
# calls green_triangle at 60 to 76 complex energies, one at a time, since
# the adaptive contour picks each point after the last ones, and the lower
# half of the contour asks for the same energies and broadenings as the
# upper half (greentk/selfenergy._triangle_green takes the conjugate). Inside
# a block "with keep_green_mesh():" the mesh of a Hamiltonian, recognized on
# its Bloch matrices and nk, is diagonalized once and kept, and so is the
# Green's function of every energy and broadening, so the lower half costs
# nothing and every point of the upper half costs its simplex sum only. The
# numbers are the ones of a call per point. One mesh is kept at a time, the
# eigenvectors that a single call holds anyway, and all of it is dropped at
# the end of the block.
_green_store = None


@contextlib.contextmanager
def keep_green_mesh():
    """Keep the mesh and the Green's functions of green_triangle between
    its calls inside the block (see _green_store above)"""
    global _green_store
    if _green_store is not None: # an outer block keeps them already
        yield
        return
    _green_store = []
    try: yield
    finally: _green_store = None


def _kept_green_mesh(h,nk):
    """the kept mesh of h on nk^d points, diagonalized now when there is
    none or when the kept one belongs to another Hamiltonian or nk. A
    Hamiltonian without Bloch matrices cannot be recognized, so its mesh is
    built and not kept"""
    nks = nk_per_direction(nk,h.dimensionality)
    for mesh in _green_store:
        if mesh.nk==nks and mesh.dim==h.dimensionality and \
                _same_bloch(mesh.bloch,h): return mesh
    # the old mesh goes before the new one is built: from the store, and
    # from the name of the loop above, which still holds it
    mesh = None
    _green_store.clear()
    mesh = _GreenMesh(h,nk)
    if mesh.bloch is not None:
        mesh.bloch = (mesh.bloch[0].copy(),mesh.bloch[1].copy())
        _green_store[:] = [mesh] # one mesh at a time
    return mesh


def _same_bloch(data,h):
    """whether the Bloch matrices and lattice vectors data are the ones of
    h, exactly"""
    if h.is_sparse: h = h.get_dense()
    other = getattr(h.get_hk_gen(),"bloch_data",None)
    if data is None or other is None: return False
    return all(a.shape==b.shape and np.array_equal(a,b)
               for (a,b) in zip(data,other))
