# Probe behind qtt_matrix_integration.md: three ways to integrate the
# entries of a density matrix over the Brillouin zone, counted in k-points.
# Nothing here is in the library. The integrand is the occupied projector
# itself (gauge invariant, no band index), in three models:
#   fs    one band on the square lattice with a frozen s-wave gap D, so
#         the sharp feature follows the whole Fermi surface
#   dirac the honeycomb lattice with a sublattice mass D, so the sharp
#         feature sits at two points
#   cell  the fs model on an L x L supercell with a modulated onsite
#         energy, fields n_i and F_i of every site (2 L^2 fields)
# and three integrators:
#   mesh  the plain sum on a uniform nk x nk mesh
#   qtci  one stacked quantics cross interpolation of all the entries on a
#         2^R x 2^R mesh, summed on the tensor train (no full mesh)
#   gk    a nested adaptive Gauss-Kronrod rule, scipy's quad_vec in ky
#         inside quad_vec in kx
# The fs and dirac fields are closed forms, so the wall time of qtci there
# is the overhead of the cross interpolation alone.
#
# Usage, from any directory with src on PYTHONPATH:
#   python qtt_matrix_integration_probe.py fs 0.3,0.1,0.03,0.01 10
#   python qtt_matrix_integration_probe.py fs 0.3,0.1,0.03 13
#   python qtt_matrix_integration_probe.py dirac 0.3,0.1,0.03,0.01,0.003 13
#   python qtt_matrix_integration_probe.py cell 0.1,0.03 9 3
# (model, gaps, R of the quantics mesh, L of the supercell). The tables of
# the note were made with an earlier form of this script, one file per
# model; this merge reproduced one row of each. At D = 0.01 the fs run
# reaches the rank cap of 800 at R = 13 and takes minutes at tolerance
# 1e-4; the note did not run it at 1e-6 at any R, so stop the R = 10 line
# after its first qtci row there. The pivot search is random, so
# the counts of qtci move from run to run, by 20% at low rank and by up
# to a factor 2 near the cap.
import sys, time
import numpy as np
from scipy.integrate import quad_vec

from pyqula.qtcitk.meshfields import _Layout, _MeshCache, _evaluator
from pyqula.qutecipytk import crossinterpolate2
from pyqula.qutecipytk.tensortrain.core import tensortrain

t2 = 0.3 # second-neighbor hopping of the square lattice
mu = -0.8 # chemical potential, away from the van Hove energy


def fields_fs(ks,D):
    """n(k), F(k), n cos kx, F cos ky of the s-wave state"""
    cx = np.cos(2*np.pi*ks[:,0]); cy = np.cos(2*np.pi*ks[:,1])
    xi = -2*(cx+cy) - 4*t2*cx*cy - mu
    E = np.sqrt(xi*xi+D*D)
    n = 0.5*(1-xi/E); F = 0.5*D/E
    return np.stack([n,F,n*cx,F*cy],axis=-1)


def fields_dirac(ks,D):
    """entries of the occupied projector of the massive honeycomb lattice"""
    f = 1 + np.exp(2j*np.pi*ks[:,0]) + np.exp(2j*np.pi*ks[:,1])
    E = np.sqrt(D*D+np.abs(f)**2)
    g = f*np.exp(-2j*np.pi*ks[:,0])
    return np.stack([D/E,f.real/E,f.imag/E,g.real/E],axis=-1)


def supercell(L,W=0.4,seed=1):
    """onsite energies and hopping matrices of the L x L supercell"""
    N = L*L
    rng = np.random.default_rng(seed)
    x = np.arange(L)
    ons = W*np.cos(2*np.pi*(x[:,None]+0.3)/L)*np.cos(2*np.pi*(2*x[None,:]+0.1)/L)
    ons = (ons + 0.1*rng.standard_normal((L,L))).ravel() - mu
    hops = {} # cell shift -> matrix
    for i in range(L):
        for j in range(L):
            for (di,dj,t) in [(1,0,-1.),(-1,0,-1.),(0,1,-1.),(0,-1,-1.),
                    (1,1,-t2),(-1,-1,-t2),(1,-1,-t2),(-1,1,-t2)]:
                i2 = i+di; j2 = j+dj
                m = hops.setdefault((i2//L,j2//L),np.zeros((N,N)))
                m[(i2%L)*L+(j2%L),i*L+j] += t
    ds = np.array(list(hops),dtype=float)
    Ts = np.array([hops[d] for d in hops])
    return ons,ds,Ts


def make_fields_cell(L):
    ons,ds,Ts = supercell(L)
    def fields(ks,D):
        """n_i and F_i of every site. The hoppings are real, so the hole
        block is minus the electron one and the paired state follows from
        the normal eigenstates"""
        ph = np.exp(2j*np.pi*(ks[:,:2]@ds.T))
        h = np.einsum("kd,dij->kij",ph,Ts) + np.diag(ons)[None]
        e,u = np.linalg.eigh(h)
        E = np.sqrt(e*e+D*D); w = np.abs(u)**2
        n = np.einsum("kin,kn->ki",w,0.5*(1-e/E))
        F = np.einsum("kin,kn->ki",w,0.5*D/E)
        return np.concatenate([n,F],axis=1)
    return fields


def mesh_sum(fields,nk,D,chunk=65536):
    """the plain mesh sum, in chunks of rows"""
    k = np.arange(nk)/nk
    rows = max(1,chunk//nk)
    out = 0.
    for i in range(0,nk,rows):
        g = np.stack(np.meshgrid(k[i:i+rows],k,indexing="ij"),axis=-1)
        out = out + fields(g.reshape(-1,2),D).sum(axis=0)
    return out/nk**2


def run_qtci(fields,nf,R,D,tol,maxbond=800):
    """stacked quantics TCI of the nf fields, summed on the train. Returns
    the integrals, the distinct k-points, the rank and the wall time"""
    layout = _Layout(R,2,None,nfield=nf)
    cache = _MeshCache(lambda ks: fields(ks,D),layout)
    nc = 32; stride = layout.n//nc # the coarse scan seeds one pivot per field
    g = np.meshgrid(np.arange(nc)*stride,np.arange(nc)*stride,indexing="ij")
    idx = np.stack([x.ravel() for x in g],axis=1)
    lin = np.ravel_multi_index(tuple(idx.T),(layout.n,)*2)
    f0 = np.abs(cache.get(lin,slice(None)))
    piv = [layout.encode(idx[int(np.argmax(f0[:,f]))],f) for f in range(nf)]
    t0 = time.time()
    tci,rk,err = crossinterpolate2(np.float64,_evaluator(cache,layout),
            layout.localdims,initialpivots=piv,tolerance=tol,
            maxbonddim=maxbond,pivotsearch="full")
    tt = tensortrain(tci)
    s = tt.sum(dims=tuple(range(1,len(layout.localdims))))
    vals = np.array([s.sitetensors()[0][0,f,0] for f in range(nf)])
    return vals/layout.n**2,cache.count,int(max(tt.linkdims())),time.time()-t0


def run_gk(fields,D,eps):
    """nested adaptive Gauss-Kronrod. Returns the integrals, the number
    of k-points and the wall time"""
    count = [0]
    def f(kx,ky):
        count[0] += 1
        return fields(np.array([[kx,ky]]),D)[0]
    def inner(kx):
        return quad_vec(lambda ky: f(kx,ky),0.,1.,epsabs=eps,epsrel=0.,
                limit=10000,quadrature="gk15")[0]
    t0 = time.time()
    out = quad_vec(inner,0.,1.,epsabs=eps,epsrel=0.,limit=10000,
            quadrature="gk15")[0]
    return out,count[0],time.time()-t0


if __name__=="__main__":
    model = sys.argv[1]
    gaps = [float(x) for x in sys.argv[2].split(",")]
    R = int(sys.argv[3])
    if model=="cell":
        L = int(sys.argv[4])
        fields = make_fields_cell(L); nf = 2*L*L
        nref = 1024; tols = [1e-3,1e-5]
    else:
        fields = dict(fs=fields_fs,dirac=fields_dirac)[model]; nf = 4
        nref = 16384; tols = [1e-4,1e-6]
    err = lambda v,ref: float(np.max(np.abs(v-ref)))
    for D in gaps:
        ref = mesh_sum(fields,nref,D)
        nk = 32
        while nk<nref:
            print(model,D,"mesh nk",nk,"error %.1e"%err(mesh_sum(fields,nk,D),ref),
                    flush=True)
            nk *= 2
        for tol in tols:
            v,cnt,wall = run_gk(fields,D,tol)
            print(model,D,"gk eps",tol,"points",cnt,"error %.1e"%err(v,ref),
                    "wall %.1f s"%wall,flush=True)
        for tol in tols:
            v,cnt,rank,wall = run_qtci(fields,nf,R,D,tol)
            print(model,D,"qtci tol",tol,"R",R,"points",cnt,"rank",rank,
                    "error %.1e"%err(v,ref),"wall %.1f s"%wall,flush=True)
