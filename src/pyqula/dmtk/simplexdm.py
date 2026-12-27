# Density matrix of a crystal from the linear simplex (triangle in 2D,
# tetrahedron in 3D, segment in 1D) integration of the occupations, for the
# self-consistent mean field (scftk.densitydensity.get_dm, integration=
# "triangle").
#
# The density matrix the mean field reads at a lattice vector d is
#   dm[d]_ij = int dk sum_n f(E_n(k)) e^{2 pi i k.d} conj(u_n,i(k)) u_n,j(k)
# over the Brillouin zone normalized to one. On a uniform mesh this is the
# mean over the k-points, which converges exponentially for a smooth
# integrand (an insulator), but in a metal at low temperature the Fermi
# step needs a mesh with nk of order v_F/T. Here the band energies E_n(k)
# and the field X_n(k) = e^{2 pi i k.d} conj(u_n,i) u_n,j are interpolated
# linearly inside each simplex of the uniform mesh, and the step is
# integrated exactly. Since X is linear inside the simplex, the result is a
# set of scalar vertex weights,
#   int_T theta(mu - E_L(k)) X_L(k) dk = sum_j w_j X_j,
#   w_j = int_T theta(mu - E_L(k)) lambda_j(k) dk,
# with lambda_j the barycentric coordinates, so the density matrix is the
# mean-field kernel of exact diagonalization with the Fermi occupation of
# each state replaced by w_n(k) summed over the simplices that share k. This
# is the linear tetrahedron method (P. E. Bloechl, O. Jepsen and O. K.
# Andersen, PRB 49, 16223 (1994)). The weights come from a decomposition of
# the occupied part of each simplex into sub-simplices whose vertices are
# the simplex vertices and the points where E_L = mu on its edges. Every
# denominator there is e_j - e_i with e_i <= mu < e_j, so it never
# vanishes, also for degenerate vertex energies.
#
# Four points decide how this is used.
#
# 1. The Bloch phase. e^{2 pi i k.d} is not linear in k. We keep it inside
# the interpolated field (the phase is evaluated at the vertices and
# interpolated with the projector). The alternative is to interpolate the
# phase-free projector and integrate the phase exactly. In a simplex that
# is fully occupied, the weights of the first choice are 1/nk^dim per
# vertex once summed over the simplices that share it, so the density
# matrix of a fully occupied band is exactly the uniform-mesh mean, which
# is exponentially accurate. The exact phase instead integrates the
# linearly interpolated projector times the exact phase, which has an
# error of second order in 1/nk in every simplex, occupied or not. So the
# phase in the field is exact in the Fermi sea, and both are of second
# order on the simplices cut by the Fermi surface. We measured both for
# the first-neighbor vectors of a honeycomb metal at T=0, the exact phase
# being emulated by sampling the linear fields on an m times finer mesh
# (future_development/tetrahedron_density_matrix.md). The largest error
# over the entries was the same within 7% at every nk from 24 to 192,
# 1.35e-5 with the phase in the field and 1.40e-5 with m = 8 at nk = 192.
# So the exact phase buys nothing, and only the phase in the field is
# built. As a result an insulator at T=0 gives exactly the density matrix
# of exact diagonalization on the same mesh.
#
# 2. Finite temperature. The Fermi function is integrated over the linear
# simplex through its density of states: the weight at temperature T is
# the T=0 weight convolved with -f'(x),
#   w_j(mu,T) = int dx (-f'(x)) w_j(mu + x, T=0).
# w_j(mu,0) is a polynomial in mu between two vertex energies, so the
# integral is split at the vertex energies, at mu and at a few multiples
# of T, and each piece is done by Gauss-Legendre quadrature in the variable
# f(x), in which -f'(x) dx is flat. Above the highest vertex energy the
# weight is constant and that piece is exact, f(e_max - mu)/(dim+1). The
# quadrature error, against an adaptive quadrature, is below 3e-9 in
# units of the simplex volume for T from 1e-4 to 0.3 of the energy spread
# of the simplex, with 8 nodes per piece. T=0 is the step itself.
# When no vertex energy is within the cutoff of the Fermi function, 40 T
# of mu, the T=0 weight is one polynomial of degree dim+1 over the whole
# window, and the pieces are not needed: the three-node Gauss rule of the
# weight -f'(x), the nodes mu and mu +- pi sqrt(7/5) T with the weights
# 32/42 and 5/42, integrates a polynomial of degree 5 exactly. It holds
# the Sommerfeld series, w + (pi^2 T^2/6) w'' + (7 pi^4 T^4/360) w'''',
# which ends there, without a derivative. This is every simplex cut by the
# Fermi surface at a low T, such as the T = 1e-7 of the mean field, where
# the pieces cost 208 evaluations for the same number
# (future_development/tetrahedron_density_matrix.md).
# This is not the uniform mesh at temperature T: the mesh only has to
# resolve the bands, not the Fermi function, so the same mesh serves every
# T, T=0 included.
#
# 3. The Fermi level. The number of electrons N(mu) = sum_T C_T(mu), with
# C_T the occupied volume of each simplex, is continuous and monotonous in
# mu also at T=0 (a piecewise polynomial), unlike the eigenvalue count of
# a uniform mesh, which is a staircase. So the Fermi level for a filling
# is located on the same simplices as the density matrix (get_fermi4filling
# below) and the density matrix holds the requested charge to 1e-12, with
# no partly occupied level. When the requested charge is held on a whole
# interval of mu (a gap at T=0, or at T>0 a gap wider than 2 _tcut T, since
# the Fermi function is cut there), the middle of the gap is returned. The
# search is a safeguarded Newton iteration with the simplex DOS as the
# derivative (fermi_from_energies), three or four charge evaluations in a
# metal (future_development/simplex_fermi_search.md).
# The band energy is the sum of w_n(k) E_n(k) with the same weights at T=0
# (the exact band energy of the linear bands, plus the Bloechl term of
# point 4), so the total energy of the mean field is summed with the same
# construction.
#
# 4. The Bloechl correction. Bloechl, Jepsen and Andersen add to the weights
#   dw_j = sum_{T containing j} D_T(mu) c_dim sum_{i in T} (e_i - e_j),
# with D_T the density of states of the simplex at mu and c_3 = 1/40. The
# derivation gives c_dim = 1/(2 (dim+1) (dim+2)): the mean over a simplex
# of the error E_L - E of the linear interpolation of a quadratic band is
# sum_{i<j} e_ij.A.e_ij/(2 (dim+1) (dim+2)), with e_ij the edges and A the
# Hessian, and the sum over the simplices that share a vertex turns the
# edge terms into e_i - e_j, because the star of a vertex is
# centrosymmetric on this mesh (in 2D and in 3D). So c_2 = 1/24 and
# c_1 = 1/12. The correction is a scalar weight per band, vertex and
# simplex, so it applies unchanged to a matrix-valued field such as the
# projector with its Bloch phase, entry by entry. What it can correct
# follows from sum_j dw_j = 0 in every simplex: it does not change the
# charge of any band, and so it does not move the Fermi level either. It
# acts only through the variation of the field along the band, as
# -c_dim D_T sum_{ij} (X_i - X_j)(e_i - e_j)/2. In particular, on a model
# where each band carries one fixed orbital and spin (a one-orbital
# Hubbard ferromagnet that reads only the onsite density matrix), it is
# exactly zero on the mean field and only changes the band energy. For
# X = E, the band energy, it removes the leading 1/nk^2 error: on a curved
# square-lattice band at nk = 64 the error goes from 6e-4 to 2e-7. It is
# not variational, there is no total energy whose stationary point is the
# corrected mean field, so we checked that the loop reaches the same state:
# the measurements in future_development/tetrahedron_density_matrix.md
# show the corrected and uncorrected mean fields converging to the same
# limit, the bond order of a V1 metal to 2e-9 at nk = 128. It improved the
# bond order by a factor 300 at nk = 32 there, the total energy by a
# factor 100 to 4000, and left the magnetization of a ferromagnet
# unchanged, as it has to. So it is on by default (bloechl_default).
#
# The bands are ordered by energy inside each sector of H that never mixes with
# the others (dostk/bandsectors.py), in the Fermi level, the weights and the
# band energy, as in the response functions. The two spins of a collinear magnet
# with the splitting D cross, and only when both follow the crossing the moment
# is D times the transverse response at q=0, which is the Goldstone mode of the
# mean field. A supercell has then the density matrix of its crystal.
#
# The weights are averaged over degenerate multiplets at each k before the
# contraction, which is the same as averaging the projector over the
# multiplet, as in dostk/simplexdos.py, so the result does not depend on
# the basis that eigh picks inside a multiplet. The weights of two levels that
# nearly touch at a mesh point, as at a Dirac point opened by a small field,
# go continuously to this average (dostk/bandtouching.py), so the density
# matrix is linear in the field. Two bands of one sector that touch are
# interpolated with a kink, which costs an error of order one in a window
# of width of order v/nk around the touching.
#
# For a Bogoliubov-de Gennes (Nambu) Hamiltonian the triangle reduces to
# the step density matrix of exact diagonalization on the same mesh. The
# reason is that the spectrum is symmetric, E and -E, and the bands are
# sorted at each k, so the lower half of the bands is below zero at every
# k and the upper half above: no simplex is ever partly occupied. In a
# gapped superconductor this is the exact answer on the mesh. In a state
# without a gap it is the staircase of exact diagonalization, and the
# continuous charge of the triangles is lost. So the Fermi level of a BdG
# Hamiltonian is counted as exact diagonalization counts it, on the normal
# state (the electron block) of the mesh (spectrum.normal_fermi4filling
# at T=0, since a vertex on a level is occupied by half, as a step and not
# as a Fermi-Dirac weight), and not with the triangles: the triangle count of the normal state is a
# different number, and the density matrix at that level held another
# charge (0.3604 instead of 0.35 per state with no pairing at nk=32). A
# mean field then corrects the level on the charge of the paired state
# (scftk.superscf.BdGFermiLevel). The band energy is the electronic one,
# (sum_{E<0} E_BdG + Tr h_e)/2, as in spectrum.total_energy.
# qtcitk/densitymatrix_qtci.py does the same on its reconstructed mesh.
from functools import cached_property

import numpy as np
from numba import jit, prange

from .. import parallel
from ..kpointstk.kmesh import nk_per_direction,number_of_kpoints


_ngl = 8 # Gauss-Legendre nodes per piece of the finite-T integral
_gx,_gw = np.polynomial.legendre.leggauss(_ngl)
_tcut = 40. # beyond |x| = 40 T the Fermi function is 1 or 0 to 4e-18
# the extra breakpoints of the finite-T integral, in units of T
_tbreaks = np.array([1.,2.,3.,4.,6.,8.,10.,12.,14.,18.,24.,32.,_tcut])
_block = 1024 # simplices per parallel task of the weight and charge kernels
# the Gauss rule of the weight -f'(x): the nodes 0 and +-_fnode T, with the
# weights 1 - 2 _fweight and _fweight, reproduce its moments 1,
# pi^2 T^2/3 and 7 pi^4 T^4/15, so a polynomial of degree 5 is exact
_fnode = np.pi*np.sqrt(7./5.)
_fweight = 5./42.


default_nk = 20 # mesh of get_dm when the caller gives none
bloechl_default = True # whether the mean field adds the Bloechl term,
                       # see point 4 of the module comment


def bloechl_coefficient(dim):
    """c_dim of the Bloechl correction, 1/(2 (dim+1) (dim+2))"""
    return 1./(2.*(dim+1)*(dim+2))


# ------------------------------------------------------------ T=0 kernel
#
# The occupied part of a simplex is cut into sub-simplices whose vertices
# are vertices of the simplex and points E_L = mu on its edges: the corner
# of the lowest vertex, its complement (everything but the corner of the
# highest vertex), and in 3D for e1 <= mu < e2 a prism of three
# tetrahedra. The point on the edge (i,j), with e_i <= mu < e_j, has the
# barycentric coordinates 1 - a on i and a on j, a = (mu - e_i)/(e_j - e_i).
# A sub-simplex of volume v (in units of the simplex) adds v times the mean
# of the barycentric coordinates of its vertices to the weights. Every
# volume is a product of the edge fractions a, so the weights are written
# out in closed form, with no array and no determinant: a first version
# built each barycentric vertex as an array and took the volume of a
# tetrahedron from np.linalg.det, which made the 3D weights at T>0, about
# 200 evaluations per simplex cut by the Fermi surface, 35 times slower
# than at T=0 (future_development/tetrahedron_density_matrix.md).

@jit(nopython=True,cache=True)
def _step_weights(e,p,mu,out):
    """T=0 weights int_T theta(mu - E_L) lambda_j / vol(T) for sorted vertex
    energies e[0..p-1], written to out[0..p-1] (sorted order). Returns the
    occupied fraction of the simplex, sum(out)"""
    for j in range(p): out[j] = 0.
    if mu<=e[0]: return 0.
    if mu>=e[p-1]:
        for j in range(p): out[j] = 1./p
        return 1.
    if p==2: # the segment from vertex 0 to the cut, e0 < mu < e1
        a = (mu-e[0])/(e[1]-e[0])
        out[0] = a*(2.-a)/2.
        out[1] = a*a/2.
    elif p==3:
        if mu<e[1]: # the corner of vertex 0, volume a1 a2
            a1 = (mu-e[0])/(e[1]-e[0]); a2 = (mu-e[0])/(e[2]-e[0])
            v = a1*a2/3.
            out[0] = v*(3.-a1-a2); out[1] = v*a1; out[2] = v*a2
        else: # everything but the corner of vertex 2, volume b0 b1
            b0 = (e[2]-mu)/(e[2]-e[0]); b1 = (e[2]-mu)/(e[2]-e[1])
            v = b0*b1/3.
            out[0] = 1./3.-v*b0; out[1] = 1./3.-v*b1
            out[2] = 1./3.-v*(3.-b0-b1)
    else:
        if mu<e[1]: # the corner of vertex 0, volume a1 a2 a3
            a1 = (mu-e[0])/(e[1]-e[0]); a2 = (mu-e[0])/(e[2]-e[0])
            a3 = (mu-e[0])/(e[3]-e[0])
            v = a1*a2*a3/4.
            out[0] = v*(4.-a1-a2-a3); out[1] = v*a1
            out[2] = v*a2; out[3] = v*a3
        elif mu<e[2]: # a prism (v0,p02,p03)-(v1,p12,p13), three tetrahedra
            a02 = (mu-e[0])/(e[2]-e[0]); a03 = (mu-e[0])/(e[3]-e[0])
            a12 = (mu-e[1])/(e[2]-e[1]); a13 = (mu-e[1])/(e[3]-e[1])
            vA = a02*a03/4. # (v0,p02,p03,v1)
            vB = a03*(1.-a02)*a12/4. # (p02,p03,v1,p12)
            vC = (1.-a03)*a12*a13/4. # (p03,v1,p12,p13)
            out[0] = vA*(3.-a02-a03)+vB*(2.-a02-a03)+vC*(1.-a03)
            out[1] = vA+vB*(2.-a12)+vC*(3.-a12-a13)
            out[2] = vA*a02+vB*(a02+a12)+vC*a12
            out[3] = vA*a03+vB*a03+vC*(a03+a13)
        else: # everything but the corner of vertex 3, volume b0 b1 b2
            b0 = (e[3]-mu)/(e[3]-e[0]); b1 = (e[3]-mu)/(e[3]-e[1])
            b2 = (e[3]-mu)/(e[3]-e[2])
            v = b0*b1*b2/4.
            out[0] = 0.25-v*b0; out[1] = 0.25-v*b1; out[2] = 0.25-v*b2
            out[3] = 0.25-v*(4.-b0-b1-b2)
    s = 0.
    for j in range(p): s += out[j]
    return s


@jit(nopython=True,cache=True)
def _step_dos(e,p,mu):
    """T=0 density of states of the simplex at mu, d(occupied fraction)/dmu,
    for sorted vertex energies"""
    if mu<=e[0] or mu>=e[p-1]: return 0.
    if p==2: return 1./(e[1]-e[0])
    if p==3:
        if mu<e[1]: return 2.*(mu-e[0])/((e[1]-e[0])*(e[2]-e[0]))
        return 2.*(e[2]-mu)/((e[2]-e[0])*(e[2]-e[1]))
    if mu<e[1]:
        return 3.*(mu-e[0])**2/((e[1]-e[0])*(e[2]-e[0])*(e[3]-e[0]))
    if mu<e[2]:
        return 3./((e[2]-e[0])*(e[3]-e[0]))*((e[1]-e[0])+2.*(mu-e[1])
                -(e[2]+e[3]-e[0]-e[1])*(mu-e[1])**2/((e[2]-e[1])*(e[3]-e[1])))
    return 3.*(e[3]-mu)**2/((e[3]-e[0])*(e[3]-e[1])*(e[3]-e[2]))


# ------------------------------------------------------------ finite T

@jit(nopython=True,cache=True)
def _fermi(x,T):
    if x>=0.:
        ex = np.exp(-x/T)
        return ex/(1.+ex)
    return 1./(1.+np.exp(x/T))


@jit(nopython=True,cache=True)
def _knots(e,p,T,tbreaks,kn):
    """sorted breakpoints of the finite-T integral inside [e0, e_(p-1)]
    clipped to |x| <= tcut T: the vertex energies, 0 and +-tbreaks*T.
    Returns their number"""
    lo = max(e[0],-tbreaks[-1]*T); hi = min(e[p-1],tbreaks[-1]*T)
    m = 0
    kn[m] = lo; m += 1
    kn[m] = hi; m += 1
    for j in range(p):
        if e[j]>lo and e[j]<hi: kn[m] = e[j]; m += 1
    if 0.>lo and 0.<hi: kn[m] = 0.; m += 1
    for t in tbreaks:
        for s in (-t*T,t*T):
            if s>lo and s<hi: kn[m] = s; m += 1
    kn[:m].sort()
    return m


@jit(nopython=True,cache=True)
def _window_is_clear(e,p,L):
    """whether no vertex energy (measured from mu) is inside the window
    |x| < L of the Fermi function, so that the T=0 weights, their sum and
    the T=0 DOS are each one polynomial of x over the whole window. The
    weights and the charge kernel ask this same function, so that they
    take the same rule on every simplex"""
    for j in range(p):
        if e[j]>-L and e[j]<L: return False
    return True


@jit(nopython=True,cache=True)
def _weights_T(e,p,T,gx,gw,tbreaks,out,tmp,kn):
    """weights at temperature T for sorted vertex energies e (measured from
    mu), into out; returns the occupied fraction and the density of states
    of the simplex at temperature T (zero for a flat simplex, whose
    Bloechl term vanishes anyway).

    Each piece between two knots a < b, on one side of 0, adds
    int_a^b (-f'(x)) g(x) dx, with g the T=0 weights and the T=0 DOS at
    mu = x, by Gauss-Legendre quadrature in phi = f(|x|), in which
    -f'(x) dx = |dphi|. The weights and the DOS are read at the same nodes,
    in one pass over the knots. With no vertex in the window g is one
    polynomial, and the three nodes of the Gauss rule of -f' are exact"""
    for j in range(p): out[j] = 0.
    L = tbreaks[-1]*T
    if e[0]>=L: return 0.,0.
    if e[p-1]<=-L:
        for j in range(p): out[j] = 1./p
        return 1.,0.
    if _window_is_clear(e,p,L):
        dos = 0.
        for q in range(-1,2):
            c = 1.-2.*_fweight if q==0 else _fweight
            x = q*_fnode*T
            _step_weights(e,p,x,tmp)
            for j in range(p): out[j] += c*tmp[j]
            dos += c*_step_dos(e,p,x)
        s = 0.
        for j in range(p): s += out[j]
        return s,dos
    ftop = _fermi(e[p-1],T) # the constant piece above the top vertex
    for j in range(p): out[j] = ftop/p
    dos = 0.
    if e[p-1]>e[0]:
        m = _knots(e,p,T,tbreaks,kn)
        for i in range(m-1):
            a = kn[i]; b = kn[i+1]
            if b<=a: continue
            if b<=0.: # mirror: x = -u, u in [-b,-a]
                sgn = -1.; u0 = -b; u1 = -a
            else:
                sgn = 1.; u0 = a; u1 = b
            f0 = _fermi(u0,T); f1 = _fermi(u1,T) # f0 > f1
            h = (f0-f1)/2.; c = (f0+f1)/2.
            if h<=0.: continue
            for q in range(gx.shape[0]):
                phi = c+h*gx[q]
                x = sgn*T*(np.log1p(-phi)-np.log(phi))
                _step_weights(e,p,x,tmp)
                for j in range(p): out[j] += gw[q]*h*tmp[j]
                dos += gw[q]*h*_step_dos(e,p,x)
    s = 0.
    for j in range(p): s += out[j]
    return s,dos


@jit(nopython=True,cache=True)
def _sorted_vertices(es,sim,it,n,mu,e,perm,p):
    for v in range(p):
        e[v] = es[sim[it,v],n]-mu
        perm[v] = v
    for i in range(1,p): # insertion sort, carrying the permutation
        x = e[i]; ix = perm[i]
        j = i-1
        while j>=0 and e[j]>x:
            e[j+1] = e[j]; perm[j+1] = perm[j]
            j -= 1
        e[j+1] = x; perm[j+1] = ix


@jit(nopython=True,parallel=True,cache=True)
def _simplex_weights_jit(sim,es,mu,T,bcoef,gx,gw,tbreaks,out):
    """per simplex, band and vertex (in the vertex order of sim): the
    weight in units of the simplex volume, with the Bloechl term when
    bcoef != 0"""
    ns = sim.shape[0]; p = sim.shape[1]; nb = es.shape[1]
    nblk = (ns+_block-1)//_block
    for ib in prange(nblk): # the work arrays once per block of simplices
        e = np.zeros(p); perm = np.zeros(p,dtype=np.int64)
        w = np.zeros(p); tmp = np.zeros(p)
        kn = np.zeros(p+3+2*tbreaks.shape[0])
        for it in range(ib*_block,min(ns,(ib+1)*_block)):
            for n in range(nb):
                _sorted_vertices(es,sim,it,n,mu,e,perm,p)
                if T>0.: frac,D = _weights_T(e,p,T,gx,gw,tbreaks,w,tmp,kn)
                else:
                    _step_weights(e,p,0.,w)
                    D = _step_dos(e,p,0.) if bcoef!=0. else 0.
                if bcoef!=0. and D!=0.:
                    es_sum = 0.
                    for i in range(p): es_sum += e[i]
                    for j in range(p): w[j] += bcoef*D*(es_sum-p*e[j])
                for j in range(p): out[it,n,perm[j]] = w[j]


# ------------------------------------------------------------ charge and DOS
#
# The Fermi search needs the charge N(mu) and its derivative, the density
# of states, at each trial level. The kernel below gives both in one pass
# over the simplices. The occupied fraction of a simplex is the closed form
# of sum_j w_j, so no weight array is formed, and at T>0 the fraction and
# the DOS are read at the same quadrature nodes and knots as _weights_T.

@jit(nopython=True,cache=True)
def _step_fraction(e,p,mu):
    """T=0 occupied fraction of the simplex, sum of _step_weights, in closed
    form for sorted vertex energies"""
    if mu<=e[0]: return 0.
    if mu>=e[p-1]: return 1.
    if p==2: return (mu-e[0])/(e[1]-e[0])
    if p==3:
        if mu<e[1]: return (mu-e[0])**2/((e[1]-e[0])*(e[2]-e[0]))
        return 1.-(e[2]-mu)**2/((e[2]-e[0])*(e[2]-e[1]))
    if mu<e[1]:
        return (mu-e[0])**3/((e[1]-e[0])*(e[2]-e[0])*(e[3]-e[0]))
    if mu<e[2]:
        x = mu-e[1]; e10 = e[1]-e[0]
        return (e10*e10+3.*e10*x+3.*x*x-(e[2]+e[3]-e[0]-e[1])*x**3
                /((e[2]-e[1])*(e[3]-e[1])))/((e[2]-e[0])*(e[3]-e[0]))
    return 1.-(e[3]-mu)**3/((e[3]-e[0])*(e[3]-e[1])*(e[3]-e[2]))


@jit(nopython=True,cache=True)
def _charge_dos_T(e,p,T,gx,gw,tbreaks,kn):
    """occupied fraction and DOS of the simplex at temperature T, for sorted
    vertex energies measured from mu, with the knots and nodes of
    _weights_T. A flat simplex is a step, f(e - mu), whose derivative
    f(1-f)/T is its DOS"""
    L = tbreaks[-1]*T
    if e[0]>=L: return 0.,0.
    if e[p-1]<=-L: return 1.,0.
    if _window_is_clear(e,p,L): # the three nodes, as in _weights_T
        c = 0.; d = 0.
        for q in range(-1,2):
            cq = 1.-2.*_fweight if q==0 else _fweight
            x = q*_fnode*T
            c += cq*_step_fraction(e,p,x)
            d += cq*_step_dos(e,p,x)
        return c,d
    ftop = _fermi(e[p-1],T)
    if e[p-1]<=e[0]: return ftop,ftop*(1.-ftop)/T
    c = ftop; d = 0.
    m = _knots(e,p,T,tbreaks,kn)
    for i in range(m-1):
        a = kn[i]; b = kn[i+1]
        if b<=a: continue
        if b<=0.: # mirror, as in _weights_T
            sgn = -1.; u0 = -b; u1 = -a
        else:
            sgn = 1.; u0 = a; u1 = b
        f0 = _fermi(u0,T); f1 = _fermi(u1,T)
        h = (f0-f1)/2.; cc = (f0+f1)/2.
        if h<=0.: continue
        for q in range(gx.shape[0]):
            phi = cc+h*gx[q]
            x = sgn*T*(np.log1p(-phi)-np.log(phi))
            c += gw[q]*h*_step_fraction(e,p,x)
            d += gw[q]*h*_step_dos(e,p,x)
    return c,d


@jit(nopython=True,parallel=True,cache=True)
def _charge_dos_jit(sim,es,mu,T,gx,gw,tbreaks):
    """sum over simplices and bands of the occupied fraction and of the
    DOS, in blocks so that the sum does not depend on the threads"""
    ns = sim.shape[0]; p = sim.shape[1]; nb = es.shape[1]
    L = tbreaks[-1]*T
    nblk = (ns+_block-1)//_block
    cs = np.zeros(nblk); ds = np.zeros(nblk)
    for ib in prange(nblk):
        e = np.zeros(p); perm = np.zeros(p,dtype=np.int64)
        kn = np.zeros(p+3+2*tbreaks.shape[0])
        c = 0.; d = 0.
        for it in range(ib*_block,min(ns,(ib+1)*_block)):
            for n in range(nb):
                lo = es[sim[it,0],n]; hi = lo
                for v in range(1,p):
                    x = es[sim[it,v],n]
                    if x<lo: lo = x
                    if x>hi: hi = x
                if lo-mu>=L: continue # empty, also at T=0
                if hi-mu<=-L: # full
                    c += 1.
                    continue
                _sorted_vertices(es,sim,it,n,mu,e,perm,p)
                if T>0.:
                    cc,dd = _charge_dos_T(e,p,T,gx,gw,tbreaks,kn)
                    c += cc; d += dd
                else:
                    c += _step_fraction(e,p,0.); d += _step_dos(e,p,0.)
        cs[ib] = c; ds[ib] = d
    return np.sum(cs),np.sum(ds)


# ------------------------------------------------------------ weights

_chunk = 2**18 # simplices per call of the weight kernel


def _simplices(dim,nk,simplex_mesh=None):
    """the simplices of the uniform nk^dim mesh and their volume fraction,
    dostk.simplexdos.simplices(dim,nk), or simplex_mesh when the caller has
    built that pair already. In 3D the pair is 192 bytes per k-point, so a
    caller that integrates the same mesh several times (several Fermi
    levels, or the Fermi search and the density matrix of one mean-field
    iteration) builds it once and passes it down"""
    if simplex_mesh is None:
        from ..dostk.simplexdos import simplices
        return simplices(dim,nk)
    sim,frac = simplex_mesh
    per_cell = {1:1,2:2,3:6}.get(dim,0) # simplices per cell of the mesh
    if sim.ndim!=2 or sim.shape!=(per_cell*number_of_kpoints(nk,dim),dim+1):
        raise ValueError("the simplices passed do not belong to the "
                "uniform mesh with nk="+str(nk)+" and dim="+str(dim)+": got "
                "an array of shape "+str(sim.shape)+", built by "
                "dostk.simplexdos.simplices(dim,nk)")
    return sim,frac


def simplex_weights(dim,nk,es,mu=0.,T=0.,bloechl=False,simplex_mesh=None):
    """Occupation weights w[k,n] of every state of the uniform nk^dim mesh
    (row-major, as klist.kmesh), from the linear simplex integration of the
    Fermi function at chemical potential mu and temperature T. Summed over
    k and n they give the number of electrons per unit cell. A fully
    occupied state has w = 1/nk^dim, the weight of the uniform mesh.
    simplex_mesh: None, or the pair dostk.simplexdos.simplices(dim,nk)
    built by the caller, so that it is not built again"""
    sim,frac = _simplices(dim,nk,simplex_mesh)
    es = np.ascontiguousarray(es,dtype=np.float64)
    nb = es.shape[1]
    T = 0. if T is None else float(abs(T))
    bcoef = bloechl_coefficient(dim) if bloechl else 0.
    parallel.set_num_threads()
    w = np.zeros(es.shape[0]*nb)
    for i0 in range(0,len(sim),_chunk):
        s = sim[i0:i0+_chunk]
        out = np.zeros((len(s),nb,s.shape[1]))
        _simplex_weights_jit(s,es,float(mu),T,bcoef,_gx,_gw,_tbreaks,out)
        idx = (s[:,None,:]*nb+np.arange(nb)[None,:,None]).ravel()
        w += np.bincount(idx,weights=out.ravel(),minlength=len(w))
    return w.reshape(es.shape)*frac


def state_weights(dim,nk,es,mu=0.,T=0.,bloechl=False,corners=None,
        tol=0.,groups=None,at_corners=False):
    """The weights of simplex_weights as they multiply the states of each
    k-point: averaged over the levels closer than tol, and with the
    difference between two levels that nearly touch reduced to the part of
    the star that their states represent (dostk/bandtouching.py). The sum at
    each k-point, and so the charge, is the one of simplex_weights.

    corners is the bandsectors.MeshCorners of the mesh when its bands es are
    ordered by sectors, None for bands ordered by energy. at_corners=True keeps
    the weights of the corners of a closed mesh apart, w[c,n] with the bands of
    each corner, for an operator that is not periodic. groups as in
    bandtouching.average_weights"""
    from ..dostk.bandsectors import MeshCorners
    from ..dostk.bandtouching import average_weights
    if corners is None: corners = MeshCorners(dim,nk)
    es = np.ascontiguousarray(es,dtype=np.float64)
    w = simplex_weights(dim,nk,corners.to_corners(es),mu=mu,T=T,
            bloechl=bloechl,simplex_mesh=corners.simplices)
    if at_corners: w = corners.split_points(w)
    else: w = corners.to_points(w)[:,:,None]
    average_weights(corners,es,w,tol,mu,0. if T is None else abs(T),
            groups=groups)
    return corners.join_corners(w) if at_corners else w[:,:,0]


def simplex_charge(dim,nk,es,mu=0.,T=0.,simplex_mesh=None):
    """Electrons per unit cell at chemical potential mu and temperature T,
    the sum of simplex_weights without forming them"""
    return simplex_charge_dos(dim,nk,es,mu=mu,T=T,
            simplex_mesh=simplex_mesh)[0]


def simplex_charge_dos(dim,nk,es,mu=0.,T=0.,simplex_mesh=None):
    """Electrons per unit cell and density of states per unit cell, dN/dmu,
    at chemical potential mu and temperature T, in one pass. simplex_mesh
    as in simplex_weights"""
    sim,frac = _simplices(dim,nk,simplex_mesh)
    es = np.ascontiguousarray(es,dtype=np.float64)
    T = 0. if T is None else float(abs(T))
    return _charge_and_dos(sim,frac,es,float(mu),T)


def _charge_and_dos(sim,frac,es,mu,T):
    """(N, dN/dmu) per unit cell on the simplices sim of volume frac"""
    parallel.set_num_threads()
    c,d = _charge_dos_jit(sim,es,mu,T,_gx,_gw,_tbreaks)
    return c*frac,d*frac


def _staircase_guess(es,target):
    """Fermi level of the uniform mesh, each state counted as a step that is
    half occupied at its energy, interpolated linearly between two states.
    target is the charge per unit cell"""
    x = es.ravel()
    if len(x)<2: return float(x[0])
    t = target*es.shape[0]-0.5 # fractional index into the sorted energies
    i = int(np.clip(np.floor(t),0,len(x)-2))
    s = np.partition(x,[i,i+1])
    a = min(max(t-i,0.),1.)
    return float(s[i]+a*(s[i+1]-s[i]))


def fermi_from_energies(dim,nk,es,filling,T=0.,simplex_mesh=None,scale=1.):
    """Chemical potential at which the simplex integration holds the
    fraction `filling` of the states. N(mu) is continuous, so the requested
    charge is reached exactly; when it is reached on a whole interval (a
    gap), the middle of the interval is returned.

    The root is found by a safeguarded Newton iteration, with the DOS of the
    same simplices as the derivative, inside a bracket that bisection takes
    over when a Newton step leaves it or does not halve. It starts from the
    level of the uniform mesh, so that a metal takes three or four charge
    evaluations. N is exactly flat on an interval where no simplex is
    within the cutoff of the Fermi function (tcut T, zero at T=0), and the
    DOS is exactly zero there. A level on such an interval that holds the
    charge returns its middle, which is the middle of the gap between the
    vertex energies on each side, at every T. At T=0 a flat simplex (a flat
    band, or a triangle with its corners at one energy by symmetry) is a jump
    of N. No level holds a charge inside the jump, and the side with the
    closest charge is returned. simplex_mesh as in
    simplex_weights. scale is the energy scale of the Hamiltonian,
    topologytk.green.scaled_energy(h,1.), for the tolerances of the search"""
    from ..filling import check_filling
    check_filling(filling)
    es = np.ascontiguousarray(es,dtype=np.float64)
    nb = es.shape[1]
    target = filling*nb
    emin,emax = float(np.min(es)),float(np.max(es))
    T = 0. if T is None else float(abs(T))
    pad = 1e-6*scale+50.*T
    if target<=0.: return emin-pad
    if target>=nb: return emax+pad
    sim,frac = _simplices(dim,nk,simplex_mesh)
    tol = 1e-12*nb
    rtol = 1e-9*nb # charge of a step that has converged
    L = _tbreaks[-1]*T # beyond L the Fermi function is a step
    lo,hi = emin-pad,emax+pad # N(lo) = 0 and N(hi) = nb, exactly
    xtol = 1e-14*max(scale,abs(emax)+abs(emin)) # bracket width that stops
    xstop = 1e-13*max(scale,abs(emax)+abs(emin)) # Newton step that stops
    mu = _staircase_guess(es,target)
    if not lo<mu<hi: mu = (lo+hi)/2.
    dxold = hi-lo
    for it in range(200): # bisection alone needs about 60
        c,d = _charge_and_dos(sim,frac,es,mu,T)
        r = c-target
        if r<0.: lo = mu
        elif r>0.: hi = mu
        if d==0.: # N is flat around mu, between two vertex energies
            below = es[es<=mu-L]; above = es[es>=mu+L]
            if abs(r)<=tol and len(below)>0 and len(above)>0:
                return (float(np.max(below))+float(np.min(above)))/2.
            # not at the charge: skip the flat interval
            if r<0. and len(above)>0: lo = max(lo,float(np.min(above))-L)
            if r>0. and len(below)>0: hi = min(hi,float(np.max(below))+L)
        elif r==0.: return mu
        step = r/d if d>0. else 0.
        new = mu-step
        newton = d>0. and lo<new<hi and abs(step)<=0.5*abs(dxold)
        # a simplex that is flat to rounding has a DOS of about 1e16, which
        # makes the step small with the charge still wrong
        if newton and abs(step)<=xstop:
            if abs(r)<=rtol: return new
            newton = False
        if newton: dxold = step
        else: # bisection
            dxold = 0.5*(hi-lo)
            new = lo+dxold
            if hi-lo<=xtol:
                if abs(r)<=rtol: return new
                # N jumps over the charge here, on a flat simplex: the side
                # with the closest charge, clear of the flat level
                sides = (lo-xtol,hi+xtol)
                miss = [abs(_charge_and_dos(sim,frac,es,x,T)[0]-target)
                        for x in sides]
                return sides[int(np.argmin(miss))]
        mu = new
    raise RuntimeError("the simplex Fermi search did not converge in 200 "
            "steps, target charge "+str(target)+", last level "+str(mu))


# ------------------------------------------------------------ the mesh

def check_hamiltonian(h,what):
    """Refuse what the simplex density matrix does not cover"""
    if h.dimensionality not in (1,2,3):
        raise ValueError(what+" needs a periodic Hamiltonian of "
                "dimensionality 1, 2 or 3, got "+str(h.dimensionality))
    if getattr(h,"non_hermitian",False):
        raise NotImplementedError(what+" needs a Hermitian Hamiltonian; a "
                "non-Hermitian one is solved with its biorthogonal density "
                "matrix, which only integration=\"ed\" builds")


max_memory_gb = 2. # eigenvectors of the whole mesh kept above this are
                   # recomputed instead, at the cost of a second diagonalization


class _Mesh():
    """Band energies (and eigenvectors) of h on the uniform mesh, computed
    in batches; ndiag counts the diagonalizations.

    The bands are ordered by energy inside each sector of h that never mixes
    with the others (dostk/bandsectors.py), as in the response of
    chitk/simplexchi.py: the two spins of a collinear magnet cross, and its
    moment and its transverse response only agree when both follow the
    crossing. corners are the corners of the cells, whose bands can be in
    another order. For a Bogoliubov-de Gennes h all the bands are ordered by
    energy, since its triangle is the step of exact diagonalization"""
    def __init__(self,h,nk,batch=2**14):
        from ..dostk.simplexdos import uniform_mesh
        h = h.get_dense()
        self.h = h
        self.hkgen = h.get_hk_gen()
        self.dim = h.dimensionality
        self.nk = nk_per_direction(nk,self.dim)
        self.ks = uniform_mesh(self.dim,nk)
        self.n = h.intra.shape[0]
        # a batch holds a few arrays of n^2 numbers per k-point (the Bloch
        # matrices, the eigenvectors, the weighted projectors), so it is
        # kept near 2^22 complex numbers each, 64 MB; a fixed 2^14
        # k-points held about 4 GB at n = 64
        self.batch = max(1,min(batch,2**22//(self.n*self.n)))
        self.ndiag = 0
    @cached_property # the density matrix takes the ones of the Fermi search
    def bands(self):
        from ..dostk.bandsectors import BandSectors
        return BandSectors(self.h,split=not self.h.has_eh)
    @cached_property
    def corners(self): return self.bands.corners(self.nk)
    def _pairs(self,ks,vectors=True):
        parallel.set_num_threads()
        for i0 in range(0,len(ks),self.batch):
            es,U = self.bands.diagonalize(ks[i0:i0+self.batch],vectors,
                    coupled=True)
            self.ndiag += len(es)
            yield i0,es,U
    def energies(self):
        return np.concatenate([es for (_,es,_) in self._pairs(self.ks,False)])
    def eigenpairs(self):
        """yields (i0, es, U) per batch"""
        return self._pairs(self.ks)
    def states(self,ks):
        """the eigenvectors U[k,i,n] at the k-points ks"""
        return np.concatenate([U for (_,_,U) in self._pairs(ks)])
    def fits(self):
        """whether the eigenvectors of the whole mesh fit in max_memory_gb"""
        return len(self.ks)*self.n*self.n*16 <= max_memory_gb*1e9
    def bloch_data(self):
        """the Bloch matrices and lattice vectors of h, or None"""
        return getattr(self.hkgen,"bloch_data",None)


def identity_shift(data,data0):
    """c when the Bloch data (matrices, lattice vectors) data is data0 plus
    c times the identity in the onsite matrix, to 1e-12 of the largest
    entry; None otherwise, or when either is None"""
    if data is None or data0 is None: return None
    ms,ds = data
    ms0,ds0 = data0
    if ms.shape!=ms0.shape or not np.array_equal(ds,ds0): return None
    diff = ms-ms0
    onsite = np.all(ds==0.,axis=1)
    if np.any(diff[~onsite]!=0.): return None
    d0 = np.sum(diff[onsite],axis=0)
    c = d0[0,0].real
    scale = 1e-12*max(np.max(np.abs(ms)),np.max(np.abs(ms0)))
    if np.max(np.abs(d0-c*np.identity(len(d0))))>scale: return None
    return c


# The Fermi search and the density matrix of one mean-field iteration work
# on the same mesh: the loop finds the Fermi level of h and then asks for
# the density matrix of h shifted by that level. The shift moves every band
# energy by the same constant and leaves the eigenvectors alone. So a
# search asked to keep its mesh (keep_mesh=True, which only the loop of
# scftk.densitydensity passes) leaves in _last_search its band energies,
# its eigenvectors when those of the whole mesh fit in max_memory_gb (the
# eigenvalues cost as much as the eigenpairs on the CPU, since the kernel
# of peigvalsh calls eigh), and its simplices. The next get_dm takes the
# record, and uses it when its Hamiltonian is the searched one plus a
# constant times the identity, checked on the Bloch matrices
# (identity_shift). It takes it whether it matches or not, so nothing is
# held past one iteration. An iteration then diagonalizes the mesh once
# where it did twice, or twice where it did three times when the
# eigenvectors do not fit, and builds the simplices once.
_last_search = None


def get_fermi4filling(h,filling,nk=20,T=0.,keep_mesh=False):
    """Fermi energy that holds `filling` (a fraction of the states) under
    the simplex integration of the density matrix, on the uniform nk^dim
    mesh. See the module comment, point 3. For a Bogoliubov-de Gennes
    Hamiltonian the triangle density matrix is the step one of exact
    diagonalization on the same mesh (see the module comment), so the
    count is the one of exact diagonalization on the normal state,
    spectrum.normal_fermi4filling; a mean field corrects it on the charge of
    the paired state (scftk.superscf.BdGFermiLevel). keep_mesh=True keeps
    the mesh for the get_dm that follows (see _last_search above)"""
    global _last_search
    _last_search = None # a search starts over
    if h.has_eh:
        from ..spectrum import normal_fermi4filling
        return normal_fermi4filling(h,filling,nk=nk,T=0.) # the step
    check_hamiltonian(h,"the simplex Fermi level")
    mesh = _Mesh(h,nk)
    # the mesh is kept only when the next get_dm can recognize h, which it
    # does on the Bloch matrices; without them nothing is stored
    data = mesh.bloch_data() if keep_mesh else None
    stored = None
    if data is not None and mesh.fits(): # the eigenpairs, for get_dm
        stored = []; es_all = []
        for i0,es,U in mesh.eigenpairs():
            es_all.append(es); stored.append(U)
        es = np.concatenate(es_all)
    else: es = mesh.energies()
    from ..topologytk.green import scaled_energy
    corners = mesh.corners
    mu = fermi_from_energies(mesh.dim,nk,corners.to_corners(es),filling,T=T,
            simplex_mesh=corners.simplices,scale=scaled_energy(h,1.))
    if data is not None:
        _last_search = dict(nk=mesh.nk,dim=mesh.dim,batch=mesh.batch,
                bloch=(data[0].copy(),data[1].copy()),es=es,U=stored,
                bands=mesh.bands,corners=corners)
    return mu


def _take_search(mesh):
    """(band energies, eigenvectors per batch or None) of the
    last Fermi search that kept its mesh, when the Hamiltonian of mesh is
    the searched one plus a constant times the identity on the same mesh;
    None otherwise. mesh then takes the sectors and the simplices of the
    search. The record is forgotten either way"""
    global _last_search
    last, _last_search = _last_search, None
    if last is None: return None
    if (last["nk"],last["dim"],last["batch"])!=(mesh.nk,mesh.dim,mesh.batch):
        return None
    c = identity_shift(mesh.bloch_data(),last["bloch"])
    if c is None: return None
    mesh.bands,mesh.corners = last["bands"],last["corners"]
    return last["es"]+c,last["U"]


def get_dm(h,ds,nk=20,T=0.,bloechl=None,counted=False,shell=None):
    """Density matrix {d: (n,n) matrix} of h at zero chemical potential for
    the lattice vectors ds, from the simplex integration of the
    occupations on the uniform nk^dim mesh at temperature T, in the
    convention of densitymatrix.full_dm (dm[d][i,j] = <c^dag_i c_j> between
    the cell 0 and the cell d, up to that convention's transpose).
    bloechl=None takes bloechl_default. With counted=True also returns the
    number of diagonalizations. shell: None, or for a Bogoliubov-de Gennes
    h at a filling a scftk.superscf.ShellFilling, which fills the shell of
    levels at zero energy in part when the charge misses the requested
    one, as in densitymatrix.full_dm_accumulate, since the triangle of a
    BdG h is the step of exact diagonalization. When the triangle density
    matrix misses the charge and the shell can hold it (shell.test), the
    density matrix is the one of exact
    diagonalization at T on the same mesh, with its shell filled if it
    still misses the charge; otherwise it is the triangle density matrix
    of before"""
    check_hamiltonian(h,"the simplex density matrix")
    if bloechl is None: bloechl = bloechl_default
    if not h.has_eh: shell = None # a normal state holds its charge already
    mesh = _Mesh(h,nk)
    ds = [tuple(int(x) for x in d) for d in ds]
    n = mesh.n
    searched = _take_search(mesh) # the mesh of the Fermi search of h
    if searched is not None: # h is the searched one, shifted
        es,stored = searched
        del searched
    else:
        stored = [] if mesh.fits() else None
        es_all = []
        for i0,es,U in mesh.eigenpairs():
            es_all.append(es)
            if stored is not None: stored.append(U)
        es = np.concatenate(es_all)
    keep = stored is not None # else a second pass for the eigenvectors
    nkp = len(mesh.ks)
    if shell is not None and not shell.start(h,T,nkp): shell = None
    from ..dostk.simplexdos import _degeneracy_tol
    from ..topologytk.green import scaled_energy
    w = state_weights(mesh.dim,nk,es,T=T,bloechl=bloechl,
            corners=mesh.corners,groups=mesh.bands.groups,
            tol=_degeneracy_tol(es,scaled_energy(h,1.)))
    mesh.corners = None # the simplices are not held during the contraction
    dvecs = np.array(ds,dtype=np.float64).reshape(len(ds),3)
    def build(w):
        """the density matrix of the weights w, which also hands the
        eigenpairs of the shell to it"""
        dm = {d: np.zeros((n,n),dtype=np.complex128) for d in ds}
        def add(i0,U):
            wk = w[i0:i0+len(U)]
            ks = mesh.ks[i0:i0+len(U)]
            if shell is not None: # the occupations of the weights, in [0,1]
                shell.collect(ks,es[i0:i0+len(U)],U,wk*nkp)
            active = np.nonzero(np.any(wk!=0.,axis=0))[0] # bands with weight
            if len(active)==0: return
            Ua = U[:,:,active]
            wa = wk[:,active]
            ph = np.exp(2j*np.pi*(ks@dvecs.T)) # (k,d)
            if len(ds)==1: # the phase goes into the weights, one product
                A = Ua.conj()*(wa*ph[:,0][:,None])[:,None,:]
                dm[ds[0]] += np.einsum("kin,kjn->ij",A,Ua,optimize=True)
                return
            # the weighted projector of each k-point, which does not depend
            # on the direction, P_k[i,j] = sum_n conj(U_kin) w_kn U_kjn, and
            # then every direction in one product with the Bloch phases.
            # With one direction there is nothing to share: both routes
            # do the same K n_a n^2 multiplications, and the sum over k
            # and n above is one large product, where this is a batch of
            # small ones. With D directions one product per direction
            # costs D times that and this route once. Measured at four
            # threads, the contraction alone: with one direction the
            # product above takes 4.3 ms against 10.7 ms at n = 2 and 7 ms
            # against 11 ms at n = 8, the same at n = 36, and 77 ms against
            # 57 ms at n = 72; with nine directions this route is 2.1 to 12
            # times faster from n = 2 to 72, and with two it is faster from
            # n = 8 (future_development/tetrahedron_density_matrix.md)
            P = np.matmul(Ua.conj()*wa[:,None,:],np.transpose(Ua,(0,2,1)))
            out = ph.T@P.reshape(len(P),n*n) # (d,n*n)
            for idd,d in enumerate(ds): dm[d] += out[idd].reshape(n,n)
        if keep:
            for i0,U in zip(range(0,len(mesh.ks),mesh.batch),stored): add(i0,U)
        else: # second pass
            for i0,es2,U in mesh.eigenpairs(): add(i0,U)
        return dm
    dm = build(w)
    if shell is not None and shell.test(dm):
        # the triangle misses the charge and the shell can hold it. The
        # triangle of a BdG h is meant to be the step of exact
        # diagonalization, but at T>0 the simplices with an edge on a level
        # at zero have a density of states at mu, and their Bloechl term
        # moves the weight c_dim to their far vertices (1/24 of a level at
        # E = 0.29 and 0.77 in the Zeeman state of
        # future_development/tetrahedron_density_matrix.md), which is not
        # the step. So the density matrix is built on the
        # occupations of exact diagonalization, the Fermi-Dirac weight at T
        # on the mesh, as densitymatrix.full_dm_accumulate does, and it is
        # taken whether the fill then fills its shell or finds the charge
        # held by those occupations: in both cases it is the one of "ed"
        from scipy.special import expit
        delta = T if T>0. else 1e-15 # as densitymatrix.full_dm
        shell.restart()
        dm = shell.fill(build(expit(-es/delta)/nkp))
    if counted: return dm,mesh.ndiag
    return dm


def occupied_states(h,nk=20,T=0.,mu=0.,bloechl=None):
    """Yields (ks,U,w) per batch of k-points: the eigenvectors U[k,:,n] and
    the weight w[k,n] of every state in the density matrix of get_dm at
    chemical potential mu, for an expectation value whose operator depends
    on k, sum_kn w[k,n] <U_kn|A(k)|U_kn>. A(k) can differ between the two
    ends of the Brillouin zone, as the unfolding projector of a supercell
    does, so each simplex takes its own corners (dostk.bandsectors.MeshCorners).
    With a periodic A(k) the two ends add up to the weight of get_dm"""
    check_hamiltonian(h,"the sum over the occupied states")
    if bloechl is None: bloechl = bloechl_default
    from ..dostk.simplexdos import _degeneracy_tol
    from ..topologytk.green import scaled_energy
    mesh = _Mesh(h,nk)
    es = mesh.energies()
    corners = mesh.bands.corners(nk,closed=True)
    w = state_weights(mesh.dim,nk,es,mu=mu,T=T,bloechl=bloechl,
            corners=corners,groups=mesh.bands.groups,
            tol=_degeneracy_tol(es,scaled_energy(h,1.)),at_corners=True)
    ks = corners.ks
    for i0 in range(0,len(ks),mesh.batch):
        k = ks[i0:i0+mesh.batch]
        yield k,mesh.states(k),w[i0:i0+len(k)]


def band_energy(h,nk=20,bloechl=None,mu=0.):
    """Sum of the band energies below mu per unit cell, int theta(mu-E) E,
    with the simplex weights at T=0 on the uniform nk^dim mesh: the exact
    band energy of the linearly interpolated bands, plus the Bloechl term
    when bloechl (None takes bloechl_default). For a Bogoliubov-de Gennes
    Hamiltonian it is the electronic energy,
    E = (sum_{E<0} E_BdG + Tr h_e)/2, with Tr h_e the onsite trace of the
    electron block, which is the mean of Tr h_e(k) over the mesh, as in
    spectrum.total_energy, and mu has to be zero"""
    check_hamiltonian(h,"the simplex band energy")
    if bloechl is None: bloechl = bloechl_default
    mesh = _Mesh(h,nk)
    e = band_energy_from_energies(mesh.dim,nk,mesh.energies(),
            bloechl=bloechl,mu=mu,corners=mesh.corners,
            groups=mesh.bands.groups)
    if h.has_eh:
        from .. import operators, algebra
        pe = np.array(algebra.todense(operators.get_electron(h)))
        intra = np.array(algebra.todense(h.intra))
        e = (e+np.sum(pe.diagonal().real*intra.diagonal().real))/2.
    return e


def band_energy_from_energies(dim,nk,es,bloechl=True,mu=0.,**kwargs):
    """band_energy from the band energies es[k,n] of the uniform nk^dim
    mesh (row-major, as klist.kmesh). The weights are the ones of the density
    matrix, and kwargs the arguments of state_weights"""
    w = state_weights(dim,nk,es,mu=mu,T=0.,bloechl=bloechl,**kwargs)
    return float(np.sum(w*es))
