"""l-th order nonlinear Drude (spin and charge) conductivity.

See conductivity.nonlinear_drude_conductivity for the user-facing
documentation; this module holds the implementation.

Formula
-------
Ezawa, "Third-order and fifth-order nonlinear spin-current generation in
g-wave and i-wave altermagnets, and perfectly nonreciprocal spin-current in
f-wave magnets", arXiv:2411.16036 (Phys. Rev. B 111, 125420 (2025)), Eq.
(Drude). For a Hamiltonian in which spin is a good quantum number, so that
each spin channel s = +-1 is an independent single-band problem, solving the
semiclassical Boltzmann equation recursively in the electric field gives

  sigma_s^{x^l1 y^l2 ; b} =  (-e/hbar)^(l+1) prod_{p=1..l} 1/(1/tau - i p w)
                             * Int d^D k f_s^(0) d^(l+1) eps_s
                                         / (dk_x^l1 dk_y^l2 dk_b),

with l = l1+l2. Here w is the frequency of the applied field E(t) =
Re[E e^{-i w t}], in the exp(-i w t) convention of kubo.py and
nonlinearkernel.py, and sigma gives the current at the harmonic l w,
2^(1-l) Re[sigma E^l e^{-i l w t}], since the real field is half of
E e^{-i w t} plus its conjugate. For a static field it is sigma E^l. The
p-th step of the recursion, (1/tau - i p w) f_p = (e/hbar) E d_k f_{p-1},
acts on the part of the distribution that oscillates at p w. At w = 0 the
prefactor is tau^l, which is Ezawa's static result. At l = 1 it is the
intraband part of kubo.optical_conductivity. Ezawa writes
1/(i w + 1/tau)^l instead, which at l = 1 is the complex conjugate (the
exp(+i w t) convention) and at l >= 2 is not the harmonic l w of the
relaxation-time Boltzmann equation in either convention. Only the static
limit, which is what the X-wave counting uses, is common to both.

This is the symmetric tensor component sigma_{b a1...al} with l1 of the
field indices a_j equal to x and l2 = l - l1 equal to y, which is what
_sigma returns. The current in a static field is then

  j_b = sum_{l1} binom(l,l1) sigma^{x^l1 y^l2 ; b} E_x^l1 E_y^l2,

since binom(l,l1) orderings of the field indices give the same component;
an expansion without the binomial undercounts every mixed term (at l = 2,
sigma^{xy;b} enters j_b with a factor 2). In 3D a third count l3 of field
indices equal to z joins them, with the multinomial l!/(l1! l2! l3!) in
place of the binomial. The spin and charge responses are

  sigma_spin   = (sigma_up - sigma_dn)/2,
  sigma_charge =  sigma_up + sigma_dn.

The whole content of the X-wave selection rule sits in the derivative in
that integrand. An X-wave form factor is a harmonic of order l+1 in k, so
its (l+1)-th derivative is the first one that is a nonzero constant and
every lower one integrates to zero over the zone: d-wave responds at first
order, f-wave at second, g-wave at third and i-wave at fifth. Reading off
the lowest nonvanishing order therefore measures the wave index.

That counting would put a p-wave magnet (form factor kx) at l = 0, and it
is wrong there for two separate reasons.

  * l = 0 vanishes for every band of every Hamiltonian. With F' = f,
    f(eps) d eps/dk_b = d F(eps)/dk_b is a total derivative of a periodic
    function, and its zone integral is zero: there is no current in
    equilibrium. For the p-wave continuum model the constant first
    derivative s J of the form factor is cancelled by the kinetic velocity
    averaged over a Fermi sea that the same term has shifted to
    kx = -m s J/hbar^2, which the counting leaves out (Ezawa's Eqs. (49)
    and (50)).
  * A p-wave magnet has no spin current at any order. On the square
    lattice 2t cos kx + s J sin kx = sqrt(4t^2+J^2) cos(kx - s phi), so the
    two spin bands are one band shifted rigidly along kx by +-phi. A zone
    integral does not see a rigid shift, so sigma_up = sigma_dn at every
    order and sigma_spin = 0 (Ezawa, Sec. V: "there is no spin-current
    generation in p-wave magnets").

Both zeros are exact for the zone integral but not, in general, for the sum
over a uniform k-mesh: the mesh average of a k-derivative of a periodic
function is not zero but the sum of its Fourier components at nonzero
multiples of nk (aliasing), and the p-wave shift is not a translation of
the mesh. The error falls exponentially with
nk at finite T (the integrand is analytic in a strip of width ~T/v_F): for
the p-wave model at J = 0.3, T = 0.02 and half a hopping above the band
bottom, the even orders are 3.2e-4, 1.7e-5, 6.3e-8 and 1.1e-11 at nk = 48,
96, 192 and 384. The p-wave odd orders vanish exactly on any Gamma-centered
mesh, since inversion maps eps_up(k) onto eps_dn(-k). This is different from the zeros below the threshold of the
d-, f-, g- and i-wave models, which are forced by a point-group symmetry
that the mesh respects and so are machine zeros at any nk. A small entry
that shrinks as the mesh is refined is a zero, not a threshold.

A band touching at finite temperature
-------------------------------------
Around a Dirac point at the energy E_D, at the distance q from it, the two
bands are E_D +- v q. In the sum over the two the Fermi function leaves
f'(E_D) (2 v q), and the derivative of order l+1 of v q goes as q^-l, so
the integrand goes as f'(E_D) q^(1-l). In D dimensions its integral has a
limit for l <= D only. At a higher order the semiclassical response of a
Dirac point with a thermal weight diverges, and the sum over the mesh grows
as nk^(l-1-D), as the logarithm of nk at l = D+1. In 3D the bands can touch
along a line, which two directions leave, and D = 2 is the one that counts.
The weight f'(E_D) falls exponentially with the distance of the touching to
the Fermi level over T, so a low T has none.

The orders l > min(D,2) are therefore checked. The part of the sum within
one step of the mesh from a touching (_Channel.touching and _sigma) only
tells where to look: at a quadratic touching it can be large in a sum that
has converged. When it is above _TOUCHING_TOL of the result, the sum is
repeated on the meshes nk+1 and nk+2, and the largest change decides (see
_check_change): above _CHANGE_REFUSE the order is refused, and above
_CHANGE_WARN there is a warning. Both meshes are needed, since a point such
as K of the triangular lattice is on the mesh for a multiple of three only
and nk+1 and nk+2 can be at the same distance from it. The check costs two
more meshes, for the suspicious orders alone.

A gap or an avoided crossing that the mesh steps over leaves no such part,
and it can pass without a warning: for a chain of two sites with a gap of
0.2 and the Fermi level at 0.35, the fifth order at nk=100 is four times its
converged value. So a high order needs a second nk to be trusted.

Units and normalization
-----------------------
e = hbar = 1, as elsewhere in pyqula. The Brillouin-zone integral is taken
in the density normalization Int d^D k/(2 pi)^D = (1/(N_k V_cell)) sum_k,
the same convention as conductivitytk/kubo.py, so these numbers are Ezawa's
divided by (2 pi)^D. Ratios against fermi_volume() below, which uses the
same normalization, are free of that factor -- which is how the
absolute-scale tests are written.

Gauge
-----
The bands do not need the atomic gauge that the velocity operators of
kubo.py do (only _Channel.touching takes a velocity matrix element).
Band energies are gauge invariant (the lattice-gauge and atomic-gauge Bloch
Hamiltonians differ by a k-dependent diagonal unitary), so eps_n(k) and all
of its k-derivatives are identical in both and no intracell-bond correction
arises.

Cartesian derivatives of a Bloch series
---------------------------------------
H(k) = sum_R m_R exp(i k.R) over real-space lattice vectors R (pyqula stores
the integer direction and multiplies the reduced momentum by 2 pi, see
geometrytk/bloch.py). Differentiating with respect to the *Cartesian*
momentum K_a is then just multiplication of each term by i R_a,

  d^n H/dK_{a1}...dK_{an} = sum_R m_R prod_j (i R_{a_j}) exp(i k.R),

exact at any order, with no reduced-to-Cartesian chain rule to get wrong and
no finite differences. Since the phases exp(i k.R) do not depend on which
derivative is taken, they are built once per k-mesh and reused for every
tensor component -- which is what makes a full selection-rule sweep over
orders 0..6 cheap. tests/nonlinearconductivity/ pins this against
current.hk_derivative, the repo's shared (reduced-coordinate) k-derivative,
so that the two routes are known to agree.
"""
import math
from .. import keywords
import warnings

# memory budget per k-block of the multiband Taylor recursion (see _chunks)
_CHUNK_BYTES = 1e9

import numpy as np

from .. import algebra
from .. import klist
from ..temperaturetk.defaults import fermi_surface_temperature
from .kubo import _fermi
from .kubo import _bond_vectors, _cell_factors
from ..check import require_hermitian, require_spin
from ..kpointstk.kmesh import nk_per_direction


def _axis(c):
    """Cartesian index of a component label"""
    d = {"x":0,"y":1,"z":2}
    if c in d: return d[c]
    if c in (0,1,2): return int(c)
    raise ValueError("Unknown Cartesian component "+str(c))


def _check_spin_conserving(h,tol=1e-8,what="the nonlinear Drude formula "
        "of arXiv:2411.16036"):
    """Check that every hopping matrix is block diagonal in spin.

    Without this, remove_spin() would silently discard the spin off-diagonal
    blocks. The single-band Boltzmann derivation implemented here would not
    apply to such a Hamiltonian anyway: once spin-orbit coupling mixes the
    channels, the nonlinear response picks up quantum-metric and
    Berry-curvature-dipole contributions as well (Ezawa, arXiv:2409.09241)."""
    hm = h.get_multicell()
    ms = [np.asarray(algebra.todense(hm.intra))]
    ms += [np.asarray(algebra.todense(t.m)) for t in hm.hopping]
    for m in ms:
        off = np.abs(m[0::2,1::2]).max()+np.abs(m[1::2,0::2]).max()
        if off>tol: raise ValueError(
            "spin is not a good quantum number in this Hamiltonian (spin "
            "off-diagonal terms of size "+str(off)+"); "+what+" assumes a "
            "spin-diagonal Hamiltonian")


def _spin_channels(h,what="the nonlinear Drude conductivity"):
    """Return [(s, hs)] with s = +-1 and hs the spinless Hamiltonian of that
    spin channel; what names the routine in the error messages"""
    require_spin(h,what+", whose two spin channels have to be resolved,")
    if h.has_eh: raise NotImplementedError(what+" is not implemented for "
        "Nambu (superconducting) Hamiltonians")
    require_hermitian(h,what)
    _check_spin_conserving(h,what=what)
    out = []
    for (s,channel) in [(1,"up"),(-1,"dn")]:
        hs = h.copy()
        hs.remove_spin(channel=channel)
        out.append((s,hs.get_multicell()))
    return out


def _bloch_series(hm):
    """Decompose a multicell Hamiltonian into (integer directions, Cartesian
    lattice vectors, matrices): the terms of H(k) = sum_R m_R e^{i k.R}"""
    g = hm.geometry
    avecs = np.array([g.a1,g.a2,g.a3])
    dirs = [(0,0,0)]
    ms = [np.asarray(algebra.todense(hm.intra))]
    for t in hm.hopping:
        m = np.asarray(algebra.todense(t.m))
        if np.max(np.abs(m))<1e-12: continue
        dirs.append(tuple(np.array(t.dir)[0:3]))
        ms.append(m)
    dirs = np.array(dirs,dtype=np.float64)
    return dirs,dirs@avecs,np.array(ms)


class _Channel():
    """One spin channel, with its Bloch series and the Bloch phases on a
    fixed k-mesh precomputed. Band energies come for free, and Cartesian
    derivatives of them are then obtained exactly -- see derivative()."""

    def __init__(self,hm,ks,degeneracy_tol=1e-8,nk=None):
        self.hm = hm
        self.nk = nk # k-points per direction of ks, for touching only
        self.dim = hm.dimensionality
        self.ks = np.array(ks,dtype=np.float64)
        self.dirs,self.rcart,self.ms = _bloch_series(hm)
        # the Cartesian axes along which the lattice vectors of the hoppings
        # have a component: the derivative along any other one is zero
        size = np.max(np.abs(self.rcart),axis=0)
        self.axes = [a for a in range(3) if size[a]>1e-9*np.max(size)]
        self.nbands = self.ms.shape[1]
        self.degeneracy_tol = degeneracy_tol
        self.scale = max(float(np.max(np.abs(self.ms))),1e-12)
        self.ph = np.exp(2.j*np.pi*(self.ks[:,0:3]@self.dirs.T)) # (nk,nhop)
        # cached eigenvalue Taylor coefficients. An expansion to order N
        # contains every lower order, so one expansion to the highest order
        # asked for serves every call below it.
        self._taylor = None
        self._taylor_order = -1
        self._touching = None # see touching
        if self.nbands==1: # eps(k) is H(k) itself
            self.coeffs = self.ms[:,0,0]
            self.es = np.real(self.ph@self.coeffs)[:,None]
        else: # multiorbital: diagonalize on the mesh, in chunks
            self.es = np.zeros((len(self.ks),self.nbands))
            for (lo,hi) in self._chunks():
                self.es[lo:hi] = np.linalg.eigvalsh(self._hk(slice(lo,hi)))

    def _alphas(self,N):
        """The multi-indices (p,q,r) of the Taylor coefficients up to total
        order N, ordered by total order. Only the Cartesian axes that the
        lattice vectors reach (self.axes) get a nonzero index: r = 0 for a
        layer in the xy plane and q = r = 0 for a chain along x, so they do
        the same work as with a two-index or a one-index recursion"""
        out = []
        for n in range(N+1):
            for p in range(n+1):
                for q in range(n-p+1):
                    a = (p,q,n-p-q)
                    if all(a[i]==0 or i in self.axes for i in range(3)):
                        out.append(a)
        return out

    def _chunks(self,nalpha=1):
        """Split the k-mesh into blocks small enough that the Taylor
        coefficient matrices of one block fit comfortably in memory.

        The perturbation theory below holds, per multi-index of _alphas,
        one Hamiltonian Taylor matrix, one eigenvector coefficient and one
        effective-Hamiltonian coefficient, each (nk, nb, nb) complex; with
        the temporaries that is ~64 bytes per k-point per nb^2 per
        multi-index. There are 28 multi-indices at N = 6 in 2D and 84 in
        3D, and at the ~100 orbitals of a real superlattice cell that is
        gigabytes for a full mesh, so k is processed in blocks and only
        the (much smaller) eigenvalue coefficients are kept."""
        nb = self.nbands
        per = max(1,int(_CHUNK_BYTES/max(1.,64.*nalpha*nb*nb)))
        return [(lo,min(lo+per,len(self.ks)))
                for lo in range(0,len(self.ks),per)]

    def _hk(self,ik):
        """Bloch Hamiltonian at the k-points ik of the mesh, a slice or a
        list of indices, explicitly Hermitized (the Bloch sum is Hermitian
        only up to rounding)"""
        hk = np.einsum("kh,hij->kij",self.ph[ik],self.ms)
        return (hk+np.conjugate(np.swapaxes(hk,1,2)))/2.

    def prepare(self,N):
        """Precompute the band-energy expansion to total order N, so that a
        sweep over several orders pays for it once"""
        if self.nbands>1: self._eigenvalue_taylor(N)

    def derivative(self,axes):
        """d^n eps_n/dK_{a1}...dK_{an} on the mesh, shape (nk, nbands).

        One orbital per cell is the easy case: eps(k) = H(k), and since
        H(k) = sum_R m_R e^{i k.R} the Cartesian derivative is just a
        multiplication by i R_a per order. For a multiorbital block eps_n(k)
        is an eigenvalue, and _eigenvalue_taylor propagates its Taylor
        coefficients instead. Both are exact to machine precision at any
        order -- which matters, because the X-wave selection rule is a
        statement that certain derivatives vanish *identically*, and any
        finite-difference scheme manufactures a spurious nonzero value there
        and so destroys the very thing being measured."""
        counts = [list(axes).count(a) for a in range(3)]
        # the bands do not depend on the momentum along the other axes
        if any(counts[a]>0 and a not in self.axes for a in range(3)):
            return np.zeros(self.es.shape)
        if self.nbands==1:
            w = np.ones(len(self.rcart),dtype=np.complex128)
            for a in axes: w = w*(1.j*self.rcart[:,a])
            return np.real(self.ph@(self.coeffs*w))[:,None]
        c = self._eigenvalue_taylor(sum(counts))[tuple(counts)]
        # the Taylor coefficient is the derivative divided by p! q! r!
        return c*float(math.factorial(counts[0])*math.factorial(counts[1])
                *math.factorial(counts[2]))

    def touching(self):
        """Whether the bands n and n+1 touch within one step of the mesh
        from each k-point, (nk,nbands-1) booleans.

        The change of the gap in one step, from its first and second
        derivatives along the reciprocal lattice vectors, is there larger
        than the gap itself. It is so also for a small gap that the mesh does
        not resolve, and not for one that it does. The two bands also have to
        repel each other, with a velocity matrix element between them of the
        order of the difference of their velocities, which is what makes
        their derivatives diverge. Two bands that cross without mixing, as
        the folded bands of a supercell, have smooth derivatives. This matrix
        element needs the full bond vectors, since with the lattice vectors
        alone it holds the gap times the position between the two states"""
        if self._touching is not None: return self._touching
        jac = _cell_factors(self.hm)[1] # a_i/(2 pi), one row per direction
        steps = np.linalg.pinv(jac).T # the vectors b_i
        steps = steps/np.array(nk_per_direction(self.nk,self.dim))[:,None]
        gap = np.diff(self.es,axis=1)
        def along(axes): # a derivative of the gap
            return np.diff(self.derivative(axes),axis=1)
        slope = np.array([along([a]) for a in range(3)])
        bend = np.array([[along([a,b]) for b in range(3)] for a in range(3)])
        change = np.sum(np.abs(np.einsum("ia,akn->ikn",steps,slope)),axis=0)
        change = change + np.sum(np.abs(np.einsum("ia,jb,abkn->ijkn",steps,
                steps,bend,optimize=True)),axis=(0,1))/2.
        near = gap<change
        speed = np.sum(slope**2,axis=0) # |grad(gap)|^2
        ik = np.nonzero(np.any(near,axis=1))[0]
        dr = _bond_vectors(self.hm,self.nbands)
        n = max(1,int(_CHUNK_BYTES/(200.*self.nbands**2)))
        for i in range(0,len(ik),n): # the mixing, at those k-points only
            j = ik[i:i+n]
            hk = self._hk(j)
            ws = np.linalg.eigh(hk)[1]
            mix = 0. # |<n|dH/dK|n+1>|^2
            for a in self.axes:
                v = np.einsum("kh,hij->kij",self.ph[j]*(1j*self.rcart[:,a]),
                        self.ms) + 1j*hk*dr[a] # the full bond vector
                v = np.sum(np.conjugate(ws[:,:,:-1])*(v@ws[:,:,1:]),axis=1)
                mix = mix + np.abs(v)**2
            near[j] &= mix>np.maximum(1e-2*speed[j],1e-8*np.max(speed))
        self._touching = near
        return near

    def _hamiltonian_taylor(self,N,lo,hi):
        """Hc[(p,q,r)] = (1/(p! q! r!)) d^(p+q+r)H/dKx^p dKy^q dKz^r on the
        mesh, for the multi-indices of _alphas.

        Straight from the Bloch series: each term m_R e^{i k.R} contributes
        m_R (i R_x)^p (i R_y)^q (i R_z)^r/(p! q! r!) e^{i k.R}. Exact, and
        vectorized over the whole k-mesh in one matrix product per
        multi-index."""
        out = dict()
        for (p,q,r) in self._alphas(N):
            w = ((1.j*self.rcart[:,0])**p)*((1.j*self.rcart[:,1])**q)
            if r>0: w = w*((1.j*self.rcart[:,2])**r)
            w = w/float(math.factorial(p)*math.factorial(q)
                    *math.factorial(r))
            out[(p,q,r)] = np.einsum("kh,hij->kij",self.ph[lo:hi]*w,self.ms)
        return out

    def _eigenvalue_taylor(self,N):
        """Taylor coefficients c[(p,q,r)][k,n] of the band energies,

          eps_n(k+d) = sum_{p,q,r} c[(p,q,r)] dx^p dy^q dz^r,

        by Rayleigh-Schroedinger perturbation theory carried out in the ring
        of truncated Taylor series in the three Cartesian components of d
        (only those that the lattice vectors reach, see _alphas). Writing
        H(k+d) = sum_a Hc[a] d^a and expanding the eigenpair as
        eps = sum_a e[a] d^a, v = sum_a v[a] d^a with the intermediate
        normalization u^dag v[a] = 0 for a != 0, the eigenvalue equation
        gives the standard pair of recursions

          e[a] = sum_{a' != 0} u^dag Hc[a'] v[a-a'],
          v[a] = S ( sum_{a' != 0} e[a'] v[a-a'] - sum_{a' != 0} Hc[a'] v[a-a'] )

        with S = sum_{m != n} |m><m|/(eps_m - eps_n) the reduced resolvent.
        Every mixed partial up to total order N comes out of a single pass,
        which is what the selection-rule sweep wants, and everything is
        vectorized over the k-mesh.

        This needs the band being expanded to be non-degenerate, since the
        reduced resolvent divides by eps_m - eps_n. A Dirac point sitting
        exactly on the k-mesh therefore raises rather than returning
        nonsense -- see the error message for the way out."""
        if N<=self._taylor_order: return self._taylor
        nk,nb = self.es.shape
        alphas = self._alphas(N)
        e = {a:np.zeros((nk,nb)) for a in alphas}
        e[(0,0,0)] = self.es.copy()
        for (lo,hi) in self._chunks(len(alphas)):
            for (a,c) in self._taylor_chunk(N,lo,hi,alphas).items():
                e[a][lo:hi] = c
        self._taylor = e
        self._taylor_order = N
        return e

    def _taylor_chunk(self,N,lo,hi,alphas):
        """The recursion above, on one block of the k-mesh, carried out in
        the *block* (Kato) form so that degenerate bands are handled.

        Individual band energies are not analytic where two bands touch, and
        their reduced resolvent diverges. Degeneracies are not exotic here:
        any cell with a C3 or C6 axis -- which is to say any of the
        superlattices these responses are interesting for -- has
        two-dimensional irreducible representations, and hence exactly
        degenerate bands, at its high-symmetry points.

        What is always analytic is the *sum* of the eigenvalues of a
        degenerate multiplet, since that is the trace of the effective
        Hamiltonian of a subspace separated from the rest of the spectrum
        (Kato). And the sum is all this module needs: the Fermi factor
        f(eps_n) is common to a degenerate multiplet, so

          sum_{n in block} f(eps_n) D^a eps_n = f(eps) D^a Tr H_eff.

        So bands closer than the degeneracy tolerance are grouped, the
        reduced resolvent excludes each group (S has no component inside
        it), and the eigenvalue coefficient matrix E keeps its off-diagonal
        elements within a group. Both are expressed as masks on (nb, nb)
        arrays, which keeps the whole thing vectorized over the k-mesh
        rather than needing a per-k-point list of blocks. Where no bands are
        degenerate the mask is the identity and this reduces exactly to
        ordinary non-degenerate Rayleigh-Schroedinger."""
        hc = self._hamiltonian_taylor(N,lo,hi)
        es,ws = np.linalg.eigh(self._hk(slice(lo,hi)))
        nb = self.nbands
        de = es[:,:,None]-es[:,None,:] # de[k,m,n] = eps_m - eps_n
        near = np.abs(de)<self.degeneracy_tol*self.scale # same block
        inv = np.where(near,0.,1./np.where(near,1.,de)) # reduced resolvent
        out = {a:np.zeros((hi-lo,nb)) for a in alphas}
        out[(0,0,0)] = es
        # V[a][k,i,n]: i the orbital index, n the band being expanded.
        # E[a][k,m,n]: the effective-Hamiltonian coefficients, nonzero only
        # within a degenerate group (the identity for a simple spectrum).
        v = {a:np.zeros((hi-lo,nb,nb),dtype=np.complex128) for a in alphas}
        E = {a:np.zeros((hi-lo,nb,nb),dtype=np.complex128) for a in alphas}
        v[(0,0,0)] = ws
        wsh = np.conjugate(np.swapaxes(ws,1,2)) # the bras <m|, (k,m,i)
        for a in alphas: # by total order, so every v[b] below is done
            if a==(0,0,0): continue
            hv = np.zeros((hi-lo,nb,nb),dtype=np.complex128)
            ve = np.zeros((hi-lo,nb,nb),dtype=np.complex128)
            for a2 in alphas:
                if a2==(0,0,0): continue
                b = tuple(a[i]-a2[i] for i in range(3))
                if min(b)<0: continue
                # batched matrix products (matmul, not einsum, which does
                # not reach BLAS here: measured 4.6x at nk=100)
                hv = hv+np.matmul(hc[a2],v[b])
                ve = ve+np.matmul(v[b],E[a2])
            Ea = np.matmul(wsh,hv) # <m|.|n>
            E[a] = np.where(near,Ea,0.) # keep only within a group
            out[a] = np.real(np.diagonal(Ea,axis1=1,axis2=2))
            r = ve-hv # no component inside the group, by construction
            proj = np.matmul(wsh,r)
            v[a] = np.matmul(ws,proj*inv)
        return out


def _kmesh(h,nk):
    """Uniform Gamma-centered k-mesh, nk points per periodic direction"""
    return klist.kmesh(h.dimensionality,nk=nk)


def _cell_volume(h):
    """Unit cell volume (volume in 3D, area in 2D, length in 1D)"""
    return _cell_factors(h)[2]


def _channels(h,nk,degeneracy_tol=1e-8):
    """The two spin channels, set up on a shared k-mesh, plus the 1/(N_k
    V_cell) normalization of the Brillouin-zone integral"""
    if h.dimensionality not in (1,2,3): raise ValueError(
        "the nonlinear Drude conductivity needs a periodic Hamiltonian "
        "(dimensionality 1, 2 or 3), got dimensionality "
        +str(h.dimensionality))
    ks = _kmesh(h,nk)
    chans = [(s,_Channel(hm,ks,degeneracy_tol=degeneracy_tol,nk=nk))
             for (s,hm) in _spin_channels(h)]
    return chans,1./(len(ks)*_cell_volume(h))


def _spin_splitting_guard(chans):
    """Warn if the two spin channels are the same state to within rounding.

    A spin response only means something if the two channels actually have
    different bands. When they do not -- a compensated Neel state on a
    bipartite lattice is PT symmetric and exactly spin degenerate, an
    antiferromagnet rather than an altermagnet -- sigma_spin is built out of
    rounding, and it is *not* caught by looking at the answer: the two
    channels are diagonalized independently, so near a degeneracy their
    eigenvector gauges differ and the high-order derivatives drift apart far
    more than the band energies do. Measured on a 44-site honeycomb antidot
    Neel state: bands agreeing to 1.2e-14 gave sigma_up and sigma_dn
    differing by a factor of 8, and a fifth-order "spin response" of 1.3e-3
    that looks exactly like a signal.

    So the diagnostic is the band splitting itself, which is unambiguous and
    already computed. A genuine altermagnet is nowhere near this floor."""
    es = [c.es for (s,c) in chans]
    if es[0].shape!=es[1].shape: return
    split = float(np.max(np.abs(es[0]-es[1])))
    scale = float(np.max(es[0])-np.min(es[0]))
    if scale>0. and split<_SPIN_SPLITTING_TOL*scale:
        warnings.warn(
            "the two spin channels are degenerate to within rounding "
            "(max spin splitting %.2e against a bandwidth of %.2e), so this "
            "state carries no spin response and the number returned is "
            "rounding amplified by the k-derivatives, not a signal. Either "
            "the system is not magnetic at all, or its order is spin "
            "degenerate -- a compensated Neel state on a bipartite lattice "
            "is PT symmetric and is an antiferromagnet, not an altermagnet."
            %(split,scale),RuntimeWarning,stacklevel=3)


# relative spin splitting below which the two channels are numerically the
# same state and no spin response is meaningful (see _spin_splitting_guard)
_SPIN_SPLITTING_TOL = 1e-10


def _combine(out,channel):
    """Spin/charge combination of the two spin-resolved responses"""
    if channel=="spin": return (out[1]-out[-1])/2.
    elif channel=="charge": return out[1]+out[-1]
    elif channel=="up": return out[1]
    elif channel=="dn": return out[-1]
    else: raise ValueError("Unknown channel "+str(channel))


# part of a response from the k-points next to a band touching above which
# the sum is repeated on two other meshes, and the relative changes between
# the meshes above which there is a warning and the order is refused
_TOUCHING_TOL = 1e-2
_CHANGE_WARN = 1e-2
_CHANGE_REFUSE = 1e-1


def _sigma(chans,norm,axes,b,channel,T,mu,tau,omega):
    """One tensor component, from already-built channels, and the part of it
    from the k-points next to a band touching, at the orders l > min(D,2)
    where the sum may have no limit in nk (see the module docstring). It is
    zero below them, or when it is only rounding.

    In the sum of f_n D_n + f_m D_m over two bands, with D the derivative,
    the part that diverges is (f_n - f_m)(D_n - D_m)/2. The rest has the
    derivative of the sum of the two bands, which is smooth"""
    l = len(axes)
    # e = hbar = 1; the recursion of the Boltzmann equation, one factor per
    # harmonic p w (see the module docstring)
    pref = (-1.)**(l+1)
    for p in range(1,l+1): pref = pref/(1./tau-1j*p*omega)
    pref = pref*norm
    out,near,size = dict(),dict(),0.
    for (s,c) in chans:
        f = _fermi(c.es-mu,T)
        d = c.derivative(list(axes)+[b])
        out[s] = pref*np.sum(f*d)
        near[s] = 0.
        if l>min(c.dim,2) and c.nbands>1:
            pair = np.diff(f,axis=1)*np.diff(d,axis=1)/2.
            near[s] = pref*np.sum(pair[c.touching()])
            size = max(size,np.abs(pref)*np.sum(np.abs(f*d)))
    out,near = _combine(out,channel),abs(_combine(near,channel))
    # a component that is zero by symmetry, or touchings that cancel by it
    if min(abs(out),near)<1e-12*size: near = 0.
    return out,near


def _suspicious(sigma,near):
    """Whether the band touchings carry more than _TOUCHING_TOL of an order,
    from its components sigma and their parts near of _sigma"""
    return np.max(near)>_TOUCHING_TOL*np.max(np.abs(sigma))


def _other_meshes(h,nk,degeneracy_tol,l):
    """(channels, normalization) on the meshes with one and with two more
    k-points per direction than nk, expanded for the orders up to l"""
    nks = nk_per_direction(nk,h.dimensionality)
    out = [_channels(h,[n+i for n in nks],degeneracy_tol=degeneracy_tol)
            for i in (1,2)]
    for (chans,norm) in out:
        for (s,c) in chans: c.prepare(l+1)
    return out


def _changes(meshes,l,*args):
    """The largest change of each component of order l between the first of
    the meshes, a list of (channels, normalization), and the others, a
    dictionary with the keys of _components. args are the ones of
    _components. All the changes are in units of the largest component on
    any of the meshes, so a component that is small by symmetry, or a mesh
    where the sum happens to cancel, does not give a large change by itself"""
    values = [_components(chans,norm,l,*args)[0] for (chans,norm) in meshes]
    s = np.array([list(v.values()) for v in values])
    change = np.max(np.abs(s[1:]-s[0]),axis=0)/np.max(np.abs(s))
    return dict(zip(values[0],change))


def _change_message(l,change,nk,T):
    return ("the order l="+str(l)+" of the nonlinear Drude response changes "
        "by %.3g%% of its largest component between nk=%s and the meshes with "
        "one and two more k-points per direction, since two bands touch or "
        "nearly touch at an energy that the temperature reaches. Increase "
        "nk=. If the change does not go down, this order has no limit at the "
        "touching, and only a T lower than %.3g gives one"
        %(100.*change,nk,T))


def _check_change(l,change,nk,T):
    """Refuse or report the order l by its change between meshes"""
    if change>_CHANGE_REFUSE: raise ValueError(_change_message(l,change,nk,T))
    if change>_CHANGE_WARN:
        warnings.warn(_change_message(l,change,nk,T),stacklevel=4)


@keywords.renamed_keywords(mu='fermi')
def fermi_volume(h,nk=100,T=None,fermi=0.,channel="charge"):
    """Fermi volume V^F = Int d^Dk/(2 pi)^D f^(0), in the same normalization
    as the conductivities. channel="charge" sums the two spin channels,
    "spin" takes half their difference, "up"/"dn" pick one. T=None is the
    default of the conductivities it normalizes,
    0.05 times the largest hopping (temperaturetk.defaults)."""
    T = fermi_surface_temperature(T,h)
    chans,norm = _channels(h,nk)
    out = {s:np.sum(_fermi(c.es-fermi,T))*norm for (s,c) in chans}
    return _combine(out,channel)


@keywords.renamed_keywords(mu='fermi')
def nonlinear_drude_conductivity(h,field="x",current="x",channel="spin",
        nk=100,T=None,fermi=0.,tau=1.,omega=0.,degeneracy_tol=1e-8):
    """l-th order nonlinear Drude conductivity, see
    conductivity.nonlinear_drude_conductivity for the documentation. T=None
    is 0.05 times the largest hopping (temperaturetk.defaults). An order
    that a band touching makes change with the mesh raises or warns, see the
    module docstring."""
    T = fermi_surface_temperature(T,h)
    chans,norm = _channels(h,nk,degeneracy_tol=degeneracy_tol)
    if channel=="spin": _spin_splitting_guard(chans)
    axes = [_axis(c) for c in field] # one entry per power of the field
    sigma,near = _sigma(chans,norm,axes,_axis(current),channel,T,fermi,tau,
            omega)
    if _suspicious(sigma,near):
        l,b = len(axes),_axis(current)
        meshes = [(chans,norm)]+_other_meshes(h,nk,degeneracy_tol,l)
        change = _changes(meshes,l,channel,T,fermi,tau,omega)
        key = "".join("xyz"[a] for a in sorted(axes))+";"+"xyz"[b]
        _check_change(l,change[key],nk,T)
    return sigma


@keywords.renamed_keywords(mu='fermi')
def nonlinear_drude_components(h,l,channel="spin",nk=100,T=None,fermi=0.,
        tau=1.,omega=0.,degeneracy_tol=1e-8):
    """Every component of the l-th order conductivity, as
    {"x^l1 y^l2 z^l3;b": value}: the l field powers split between the
    directions, times the current directions. The directions are x and y,
    and z too in 3D or when the lattice vectors of a chain or a layer have
    a component along z. In 3D a spin splitting that
    involves k_z (a d_xz form factor) responds only in components with a
    z. They share one k-mesh, one set of Bloch phases and one perturbation
    expansion, so this is much cheaper than the equivalent individual
    calls. T=None is 0.05 times the largest hopping (temperaturetk.defaults).
    An order that a band touching makes change with the mesh raises or
    warns, see the module docstring."""
    T = fermi_surface_temperature(T,h)
    chans,norm = _channels(h,nk,degeneracy_tol=degeneracy_tol)
    if channel=="spin": _spin_splitting_guard(chans)
    out,near = _components(chans,norm,l,channel,T,fermi,tau,omega)
    if _suspicious(list(out.values()),near):
        meshes = [(chans,norm)]+_other_meshes(h,nk,degeneracy_tol,l)
        change = _changes(meshes,l,channel,T,fermi,tau,omega)
        _check_change(l,max(change.values()),nk,T)
    return out


def _directions(chans):
    """Cartesian directions of the sweep of _components: x and y, and z too
    in 3D or when a lattice vector has a component along z. A component
    along an axis that the lattice vectors do not reach is zero"""
    z = any(c.dim==3 or 2 in c.axes for (s,c) in chans)
    return "xyz" if z else "xy"


def _components(chans,norm,l,channel,T,mu,tau,omega):
    """Components of one order, from already-built channels, and the parts
    of them from the band touchings, see _sigma"""
    dirs = _directions(chans)
    out,near = dict(),[]
    for l1 in range(l+1):
        # powers of E_y; the rest of the l powers are E_z, if there is one
        l2s = range(l-l1+1) if "z" in dirs else [l-l1]
        for l2 in l2s:
            field = "x"*l1+"y"*l2+"z"*(l-l1-l2)
            axes = [_axis(c) for c in field]
            for b in dirs:
                out[field+";"+b],n = _sigma(chans,norm,axes,_axis(b),
                        channel,T,mu,tau,omega)
                near.append(n)
    return out,near


@keywords.renamed_keywords(mu='fermi')
def nonlinear_drude_orders(h,lmax=6,channel="spin",nk=100,T=None,fermi=0.,
        tau=1.,omega=0.,degeneracy_tol=1e-8):
    """Selection-rule sweep: for each order l = 0..lmax, the largest
    |sigma^{x^l1 y^l2 z^l3 ; b}| over all of that order's components, those
    of nonlinear_drude_components.

    The lowest l at which this is nonzero is the order of the magnet, and so
    a direct readout of the X-wave index -- d gives 1, f gives 2, g gives 3
    and i gives 5 (Ezawa, arXiv:2411.16036). A p-wave magnet gives zero at
    every order, and l = 0 is zero for any Hamiltonian (see the module
    docstring); on a coarse mesh both show up as small numbers that fall
    exponentially with nk rather than as machine zeros. Taking the maximum
    over components matters: a d-wave altermagnet responds in sigma^{x;y}
    but not in sigma^{x;x}, so a sweep of one fixed component would miss it.

    Every order is evaluated from a single set of channels. That is not just
    tidiness: on a multiorbital cell the cost is dominated by the
    perturbation expansion of the band energies, which is computed once to
    the highest order needed and then cached, so the whole sweep costs about
    what its top order alone would. T=None is
    0.05 times the largest hopping (temperaturetk.defaults).

    The orders of a band touching are checked on two other meshes (see the
    module docstring). One that changes by more than 10% is NaN, with a
    warning, and the other orders keep their values."""
    T = fermi_surface_temperature(T,h)
    chans,norm = _channels(h,nk,degeneracy_tol=degeneracy_tol)
    if channel=="spin": _spin_splitting_guard(chans)
    for (s,c) in chans: c.prepare(lmax+1) # one expansion, to the top order
    orders,meshes = [],[(chans,norm)]
    for l in range(lmax+1):
        out,near = _components(chans,norm,l,channel,T,fermi,tau,omega)
        orders.append(float(np.max(np.abs(list(out.values())))))
        if _suspicious(list(out.values()),near):
            if len(meshes)==1: # the other meshes serve every order
                meshes += _other_meshes(h,nk,degeneracy_tol,lmax)
            change = _changes(meshes,l,channel,T,fermi,tau,omega)
            change = max(change.values())
            if change>_CHANGE_WARN:
                message = _change_message(l,change,nk,T)
                if change>_CHANGE_REFUSE:
                    message += ". This order is returned as NaN"
                    orders[-1] = np.nan
                warnings.warn(message,stacklevel=3)
    return orders
