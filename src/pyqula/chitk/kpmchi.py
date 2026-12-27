"""Chebyshev (KPM) dynamical response chi_AB(q,w) of large sparse
Hamiltonians.

This is the response function of chitk/chiAB.py, with the same sign, the
same normalization and the same Bloch gauge,

  chi_AB(q,w) = (1/N_k) sum_k sum_ij (f_i - f_j) <i,k|A|j,k+q> <j,k+q|B|i,k>
                / (E_i - E_j - w + i 0+),

for the total operators A and B (the cell matrices of chiAB, summed over all
the sites: the sum of every entry of chiAB_q(mode="matrix") with pAs=[A] and
pBs=[B]). h.get_chi() is chiAB's mode="trace", the local response of each
site averaged over the sites, so it equals this one divided by the number
of sites only for a cell of one site. It is computed
without diagonalizing anything, from a double Chebyshev expansion as the
KPM Kubo conductivity of conductivitytk/kpmkubo.py, with A and B in place of
the two velocities and two different Hamiltonians, H = H(k) and
H' = H(k+q), under one rescaling. So it reaches a supercell of 10^5
orbitals at the Gamma point, or a finite flake.

Formulas
--------
Write the Lehmann sum with its spectral function,

  S(w) = (1/N_k) sum_k sum_ij (f_i - f_j) A_ij B_ji delta(E_i - E_j - w),
  chi(w) = P int dw' S(w')/(w' - w) - i pi S(w).

With delta(E - H) = sum_n phi_n(E) T_n(H~), as in kpmkubo, and the moments

  mu_nm = g_n g_m Tr[A T_n(H~') B T_m(H~)]/N_k,

the spectral function is

  S(w) = int dE [f(E) - f(E - w)] sum_nm mu_nm phi_n(E - w) phi_m(E),

which is the integral of kpmkubo.absorptive at the frequency -w, times
-w/pi. The occupation factor is integrated there exactly near the Fermi
level, at any T. The principal value integral is done on a uniform grid of
spacing delta/8 over both signs of w', with the weights of
kpmkubo._kk_weights. A and B are general operators and H differs from H',
so S(w) is complex in general and S(-w) is not related to S(w): nothing of
the symmetry shortcuts of the conductivity (mu^ba = (mu^ab)^T, the
continuation to negative frequencies) is used here.

With A = B^dagger the imaginary part of chi_{B^dagger B} is the dissipative
part, the dynamical structure factor up to the Bose factor; for a Hermitian
A = B at q = 0 it is the spectrum of the observable A.

The line shape is the one of the kernel, as in kpmkubo: a Lorentzian line
of half width delta with kernel="lorentz", a Gaussian line with
kernel="jackson".
"""
import numpy as np
import scipy.sparse as sp

from .. import parallel
from ..temperaturetk.defaults import kubo_temperature
from ..conductivitytk import kpmkubo
from ..topologytk.green import scaled_energy
from .chiAB import frequencies_and_broadening


class _PairSetup():
    """H(k), H(k+q), A and B at every k-point, the common rescaling and the
    kernel, everything the pair moments need"""
    def __init__(self,h,A,B,q,nk=1,delta=0.1,npol=None,kernel="jackson",
            lorentz_lambda=3.,scale=None):
        from ..check import require_hermitian
        require_hermitian(h,"the KPM response")
        if h.has_eh: raise NotImplementedError(
            "the KPM response is not implemented for Nambu (superconducting) "
            "Hamiltonians, whose occupations are not the Fermi function of "
            "the electrons")
        kernel = kpmkubo._check_kernel(kernel,what="the KPM response")
        self.ops = kpmkubo._Operators(h)
        self.ks = kpmkubo._kpoints(h,nk)
        q = np.zeros(3) if q is None else np.array(q,dtype=np.float64)
        self.q = np.concatenate([q,np.zeros(3-len(q))])
        self.kqs = self.ks + self.q[None,:]
        self.A = _cell_operator(h,A,self.ops.n)
        self.B = _cell_operator(h,B,self.ops.n)
        self.dirs = [0] # one pair of operators, stored as the xx slot
        lo1,hi1 = kpmkubo._spectral_bounds(self.ops,self.ks)
        lo2,hi2 = kpmkubo._spectral_bounds(self.ops,self.kqs)
        self.emin,self.emax = min(lo1,lo2),max(hi1,hi2)
        if scale is None:
            self.b = (self.emax+self.emin)/2.
            self.a = 1.05*(self.emax-self.emin)/2. + scaled_energy(h,1e-6)
        else:
            self.b = 0.
            self.a = float(scale)
            if self.a<=max(abs(self.emin),abs(self.emax)): raise ValueError(
                "scale="+str(scale)+" does not cover the spectrum, "
                "which spans ["+str(self.emin)+","+str(self.emax)+"]")
        self.V = len(self.ks) # chiAB averages over the k-points
        if npol is None:
            npol = kpmkubo.npol_from_delta(self.a,delta,kernel=kernel,
                    lorentz_lambda=lorentz_lambda)
        self.npol = int(npol)
        self.M = 2*self.npol
        self.kernel = kernel
        self.g = kpmkubo._kernels[kernel](self.M,lorentz_lambda)
        self.delta = kpmkubo.line_width(self.a,self.npol,kernel=kernel,
                lorentz_lambda=lorentz_lambda)


def _cell_operator(h,A,n):
    """The cell matrix of an operator, sparse, as chiAB takes it: None is
    the identity, a name or an Operator goes through h.get_operator, and a
    matrix is taken as it is"""
    if A is None: return sp.identity(n,dtype=np.complex128,format="csr")
    if isinstance(A,np.ndarray) or sp.issparse(A): m = A
    else: m = h.get_operator(A).get_matrix()
    if not (isinstance(m,np.ndarray) or sp.issparse(m)): raise TypeError(
        "the KPM response needs operators that are a matrix of the unit "
        "cell (a local operator such as 'sz', 'density' or a projector), "
        "not a k-dependent one; got "+str(type(m)))
    m = sp.csr_matrix(m,dtype=np.complex128)
    if m.shape!=(n,n): raise ValueError("the operator has shape "
            +str(m.shape)+" and the Hamiltonian dimension "+str(n))
    return m


def _pair_vector_moments(H1,H2,A,B,X,a,b,M,memory):
    """Raw moments Tr_X[A T_n(H~2) B T_m(H~1)] = sum over the columns of X
    of L_n^dagger R_m, with L_n = T_n(H~2) A^dagger X and R_m = B T_m(H~1)
    X, as an (M,M) array. The right set is streamed in blocks of B
    polynomials, and for each block the left set is run again, as in
    kpmkubo._vector_moments"""
    n,ncol = X.shape
    nb = kpmkubo._block_size(n,ncol,1,M,memory)
    mu = np.zeros((M,M),dtype=np.complex128)
    AX = np.ascontiguousarray(A.m.conj().T@X) # A^dagger X
    R = np.empty((nb,n*ncol),dtype=np.complex128)
    L = np.empty((nb,n*ncol),dtype=np.complex128)
    right = kpmkubo._chebyshev_vectors(H1,X,a,b,M)
    for m0 in range(0,M,nb): # blocks of the right set
        m1 = min(M,m0+nb)
        for im in range(m1-m0): R[im] = B.dot(next(right)).ravel()
        left = kpmkubo._chebyshev_vectors(H2,AX,a,b,M)
        for n0 in range(0,M,nb): # blocks of the left set
            n1 = min(M,n0+nb)
            for i_n in range(n1-n0): L[i_n] = next(left).ravel().conj()
            mu[n0:n1,m0:m1] += L[:n1-n0]@R[:m1-m0].T
    return mu


def pair_moments(st,ntries=10,trace="stochastic",seed=None,memory=2.):
    """Generator of the kernel-weighted moments g_n g_m Tr[A T_n(H~(k+q))
    B T_m(H~(k))]/N_k, one (1,1,M,M) array per random vector (the layout of
    kpmkubo.moments, so that kpmkubo.absorptive takes it). With
    trace="exact" it yields a single exact sample"""
    parallel.set_num_threads()
    rng = np.random.default_rng(seed)
    gg = st.g[:,None]*st.g[None,:]
    n = st.ops.n
    probes = [kpmkubo._probe_blocks(n,trace,ntries,rng) for k in st.ks]
    H1s = [kpmkubo._CSR(st.ops.hamiltonian(k)) for k in st.ks]
    H2s = [kpmkubo._CSR(st.ops.hamiltonian(k)) for k in st.kqs]
    A,B = kpmkubo._CSR(st.A),kpmkubo._CSR(st.B)
    for blocks in zip(*probes): # loop over samples
        mu = np.zeros((st.M,st.M),dtype=np.complex128)
        for ik in range(len(st.ks)):
            for X in blocks[ik]:
                mu += _pair_vector_moments(H1s[ik],H2s[ik],A,B,X,st.a,st.b,
                        st.M,memory)
        yield (mu*gg/st.V)[None,None]


def exact_pair_moments(st):
    """The same moments from a full diagonalization of H(k) and H(k+q), the
    reference for the Chebyshev and stochastic errors (small systems
    only)"""
    mu = np.zeros((st.M,st.M),dtype=np.complex128)
    ns = np.arange(st.M)
    def tn(es): # (M,nstates)
        x = np.clip((es-st.b)/st.a,-1.,1.)
        return np.cos(ns[:,None]*np.arccos(x)[None,:])
    for k,kq in zip(st.ks,st.kqs):
        e1,U1 = np.linalg.eigh(st.ops.hamiltonian(k).toarray())
        e2,U2 = np.linalg.eigh(st.ops.hamiltonian(kq).toarray())
        Aij = U1.conj().T@st.A.toarray()@U2 # <i,k|A|j,k+q>
        Bji = U2.conj().T@st.B.toarray()@U1 # <j,k+q|B|i,k>
        # Tr[A T_n(H2) B T_m(H1)] = sum_ij A_ij Tn(E2_j) B_ji Tm(E1_i)
        mu += tn(e2)@(Aij*Bji.T).T@tn(e1).T
    return mu*(st.g[:,None]*st.g[None,:])/st.V


def spectral_function(st,mu,energies,T=0.,ne=None):
    """S(w) of the module docstring, (len(energies),) complex, from one set
    of moments: kpmkubo.absorptive at -w, which integrates
    pi int dE [f(E) - f(E+w')]/w' rho(E,E+w') at w' = -w, times -w/pi"""
    ws = -np.asarray(energies,dtype=np.float64)
    s = kpmkubo.absorptive(st,mu,ws,fermi=0.,T=T,ne=ne)[:,0,0]
    return s*ws/np.pi


def response(st,mu,energies,T=0.,ne=None,spacing=None):
    """chi(w) = P int dw' S(w')/(w' - w) - i pi S(w) from one set of
    moments, with S on a uniform grid at half-integer multiples of the
    spacing (default delta/8) over both signs of w', up to the width of
    the spectrum, beyond which S vanishes"""
    h = st.delta/8. if spacing is None else float(spacing)
    wmax = (st.emax-st.emin) + 20.*st.delta
    nw = int(np.ceil(wmax/h))
    xs = h*(np.arange(nw+1)+0.5)
    grid = np.concatenate([-xs[::-1],xs])
    # one call for the grid and for the requested energies
    S = spectral_function(st,mu,np.concatenate([grid,energies]),T=T,ne=ne)
    S,Sw = S[:len(grid)],S[len(grid):]
    # _kk_weights gives P int F(x)/(w - x) dx
    pv = -kpmkubo._kk_weights(grid,energies,h)@S
    return pv - 1j*np.pi*Sw


def kpm_chi(h,energies=None,A=None,B=None,q=None,nk=1,delta=None,T=None,
        npol=None,ntries=10,kernel="jackson",lorentz_lambda=3.,
        trace="stochastic",seed=None,scale=None,memory=2.,ne=None,
        return_error=False):
    """
    Dynamical response chi_AB(q,w) of the total operators A and B from a
    Chebyshev double expansion, for a large sparse Hamiltonian (a big
    supercell at the Gamma point or a few k-points, or a finite flake). It
    is the response of chitk/chiAB.py with the same sign, normalization and
    gauge,

      chi_AB(q,w) = (1/N_k) sum_k sum_ij (f_i - f_j) A_ij B_ji
                    / (E_i - E_j - w + i 0+),

    i at k and j at k+q, which is the sum of every entry of
    chitk.chiAB.chiAB_q(mode="matrix") with pAs=[A], pBs=[B]. h.get_chi()
    is instead the local response averaged over the sites (chiAB's
    mode="trace"), the same thing only for a cell of one site. The Fermi
    level is at zero energy, as in chiAB.

    energies : array
      frequencies w, by default 100 from -3 to 3 times the largest hopping
    A, B : operators
      a name of h.get_operator ("sz", "sublattice"...), an Operator or a
      matrix of the unit cell; None is the density. They act on the unit
      cell as in chiAB, so a finite q is the Bloch momentum transfer of a
      cell-periodic operator
    q : array
      momentum transfer, in the units of the k-points of the package (the
      reciprocal lattice vectors are 1), default 0
    nk : int
      k-points per periodic direction, default 1 (the Gamma point)
    delta : float
      half width of the line of one transition, which sets npol, by
      default 0.1 times the largest hopping
    T : float
      temperature, default delta as in chiAB
    npol, kernel, lorentz_lambda, ntries, trace, seed, scale, memory, ne
      as in the KPM conductivity (h.get_optical_conductivity with
      integration="kpm"): the number of polynomials, the kernel ("jackson"
      gives a Gaussian line, "lorentz" a Lorentzian one as in chiAB), the
      random vectors or the exact trace, the half width of the rescaled
      spectrum, the memory budget in GB and the energy nodes
    return_error : bool
      also return the standard error over the random vectors

    Returns
    -------
    (energies, chi), chi complex of shape (len(energies),); with
    return_error=True (energies, chi, error)
    """
    kpmkubo._check_trace(trace,what="the KPM response")
    energies,delta = frequencies_and_broadening(h,energies,delta)
    T = kubo_temperature(T,delta) # T=None is T=delta
    st = _PairSetup(h,A,B,q,nk=nk,delta=delta,npol=npol,kernel=kernel,
            lorentz_lambda=lorentz_lambda,scale=scale)
    # chi is linear in the moments, so without error bars the transform is
    # done once, on their mean
    samples,musum,ns = [],0.,0
    for mu in pair_moments(st,ntries=ntries,trace=trace,seed=seed,
            memory=memory):
        if return_error: samples.append(response(st,mu,energies,T=T,ne=ne))
        musum,ns = musum + mu,ns + 1
    if not return_error: return energies,response(st,musum/ns,energies,
            T=T,ne=ne)
    chi,err = kpmkubo._mean_and_error(samples)
    return energies,chi,err
