import numpy as np
from numba import jit



def get_mf_anomalous(v,dm):
    """Compute the anomalous part of the mean-field,
    input in the anomalous density matrix in Nambu basis"""
    zero = dm[(0,0,0)]*0. # zero
    mf = dict()
    for d in v: mf[d] = zero.copy()  # initialize
    for d in v: # loop over directions
        d2 = tuple(-np.array(d))
        m = anomalous_term_ij(2*v[d],dm[d2]) # get matrix
        mf[d] = mf[d] + m # add normal term
    return mf



def anomalous_term_ij(v,dm):
    """Return the anomalous term of the mean-field,
    assuming a nmabu basis"""
    # we will assume that v contains up,down in alternating order
    n = dm.shape[0] # number of spinless sites
    out = np.zeros((n,n),dtype=np.complex128)
    return anomalous_term_ij_jit(v,dm,out)



# this anomalous term enforces even superconductivity

@jit(nopython=True,cache=True)
def anomalous_term_ij_jit(v,dm,out):
    ns = len(dm)//2 # number of spinless sites
    for i in range(ns): # loop over spinless sites
        for j in range(ns): # loop over spinless sites
          out[2*i,2*j] = v[2*i,2*j+1]*dm[2*j,2*i]  # down,up
          out[2*i,2*j+1] = v[2*i,2*j]*dm[2*j+1,2*i]  # up,up
          out[2*i+1,2*j+1] = v[2*i+1,2*j]*dm[2*j+1,2*i+1]  # up,down
          out[2*i+1,2*j] = v[2*i+1,2*j+1]*dm[2*j,2*i+1]  # down,down
    return out



def get_dc_energy_anomalous(mf,dm):
    """Double-counting energy of the anomalous (pairing) mean field.

    mf: Nambu mean-field dict, as returned by get_mf_bdg (its electron and
    hole blocks are ignored, only the anomalous blocks are read).
    dm: Nambu density matrix dict, as returned by h.get_density_matrix
    (dm[i,j] = sum_occ conj(psi_i) psi_j, the transpose of the usual one).

    The anomalous part of the interaction energy is a bilinear form in the
    anomalous density matrix, and get_mf_bdg's anomalous mean field is its
    derivative, so its expectation value counts that energy exactly twice.
    The band energy of the BdG Hamiltonian therefore contains it twice and
    this returns minus it once: -<MF_anomalous>/2, with
    <X> = (1/2) sum_d Tr(dm[d].T X[d]) for a Nambu matrix, and no constant
    term since the anomalous blocks carry no diagonal. It is the pairing
    counterpart of densitydensity.get_dc_energy, which only accounts for
    the Hartree and Fock terms.

    Only the (0,1) block is read. Both mf and dm are Hermitian in real
    space (X[d] = X[-d]^dagger, and mf holds every d together with -d), so
    the (1,0) block contributes the complex conjugate of the (0,1) one,
    and the sparse density matrices of the KPM and qtci backends fill in
    only the (0,1) block, the one get_mf_bdg reads."""
    from ..superconductivity import get_eh_sector
    out = 0.0
    for d in mf: # loop over directions
        m = get_eh_sector(np.asarray(mf[d]),i=0,j=1)
        if not np.any(m): continue # no pairing in this direction
        out += np.sum(get_eh_sector(np.asarray(dm[d]),i=0,j=1)*m)
    return -out.real/2.



def enforce_eh_symmetry_anomalous(d01):
    """Enforce electron-hole symmetry in the two sectors"""
    d01 = enforce_eh_symmetry_anomalous_sector(d01)
    d10 = enforce_eh_from_sector(d01)
    return d01,d10



def enforce_eh_from_sector(d):
    """Given one sector of the Hamiltonian, return the other one"""
    out = dict() # dictionary
    for key in d:
        m = d[key] # one key
        o01 = m*0.0
        key2 = tuple(-np.array(key)) # the opposite
        out[key2] = enforce_eh_from_sector_jit(m,o01)
    return out # return


@jit(nopython=True,cache=True)
def enforce_eh_from_sector_jit(d,o):
    """Given the ee sector, return the hh sector"""
    return np.conjugate(d.T) # hermitian conjugate


def enforce_eh_symmetry_anomalous_sector(d01):
    """Enforce electron-hole symmetry in one of the sectors"""
    out01 = dict()
    for key in d01: # loop over keys
        key2 = tuple(-np.array(key)) # minus one
        o01 = d01[key]*0.0
        o01 = enforce_eh_symmetry_anomalous_jit(d01[key],d01[key2],o01)
        out01[key] = o01
    return out01



@jit(nopython=True,cache=True)
def enforce_eh_symmetry_anomalous_jit(d01,d10,o01):
    """Enforce electron-hole symmetry"""
    ns = len(d01)//2 # number of spinless sites
    for i in range(ns): # loop
        for j in range(ns): # loop
            # enforce the up|up sector
            o01[2*i,2*j+1] = d01[2*i,2*j+1] - d10[2*j,2*i+1]
            # enforce the down|down sector1
            o01[2*i+1,2*j] = d01[2*i+1,2*j] - d10[2*j+1,2*i]
            # enforce the up|down sector1 (beware of the minus sign)
            o01[2*i,2*j] = d01[2*i,2*j] + d10[2*j+1,2*i+1]
            o01[2*i+1,2*j+1] = d01[2*i+1,2*j+1] + d10[2*j,2*i]
    return o01/2.



def get_mf_bdg(v,dm,compute_anomalous=True,compute_normal=True,**kwargs):
    """Get the full BdG (Nambu) mean-field matrix.

    v: interaction matrix dict, spin-orbital sized (NOT Nambu-doubled) --
    the same convention densitydensity.get_mf_normal takes.
    dm: Nambu-doubled density matrix dict, as returned by diagonalizing a
    BdG Hamiltonian (h.has_eh=True).

    Same v/dm-in, mf-out contract as get_mf_normal(v,dm) -- this is the
    has_eh=True counterpart called by densitydensity.get_mf -- but
    internally it has to combine two genuinely different Wick-contraction
    topologies of the same density-density interaction: the normal
    (Hartree+Fock) decoupling of the electron sector <c^+c> (get_mf_normal,
    reused as-is) and the anomalous (pairing) decoupling of the <cc> sector
    (get_mf_anomalous, this module). These are not the same formula run on
    different data -- compare anomalous_term_ij_jit's index gymnastics
    against normal_term_ij_jit's -- so neither can be dropped in favor of
    the other; this function's job is only to package the two into one
    self-contained BdG decoupling step."""
    from .. import superconductivity
    from ..multihopping import MultiHopping
    from .densitydensity import get_mf_normal
    dme = dict() # electron sector of the density matrix, one per direction
    dma10 = dict() # anomalous (electron-hole) sector
    for key in dm:
        m = dm[key]
        dme[key] = superconductivity.get_eh_sector(m,i=0,j=0)
        dma10[key] = superconductivity.get_eh_sector(m,i=0,j=1)
    mfe = get_mf_normal(v,dme,**kwargs) # electron part of the mean field
    mfa01 = get_mf_anomalous(v,dma10) # anomalous part
    mfa01,mfa10 = enforce_eh_symmetry_anomalous(mfa01)
    mf = dict()
    for key in v:
        if not compute_normal: mfe[key] = mfe[key]*0.0
        if compute_anomalous:
            mf[key] = superconductivity.build_nambu_matrix(mfe[key],
                    c12=mfa10[key],c21=mfa01[key])
        else:
            mf[key] = superconductivity.build_nambu_matrix(mfe[key])
    if not MultiHopping(mf).is_hermitian(): # sanity check on the result
        raise ValueError("Non-Hermitian BdG mean field:\n%s" %
                np.round(mf[(0,0,0)],2))
    return mf # return mean field matrix



def get_charge_bdg(dm):
    """Number of electrons per unit cell held by a Nambu density matrix:
    the trace of the electron block of its onsite matrix dm[(0,0,0)],
    sum_i <c^dag_i c_i>. Every density-matrix integration of the mean
    field ("ed", "triangle", "qtci") computes these diagonal entries for a
    Bogoliubov-de Gennes Hamiltonian, dense or sparse"""
    from ..superconductivity import get_eh_sector
    m = get_eh_sector(dm[(0,0,0)],i=0,j=0)
    return float(np.real(m.diagonal().sum()))



class ShellFilling:
    """The partly filled shell of a gapless Bogoliubov-de Gennes state.

    In a state with no gap on the mesh the paired charge is a staircase in
    mu: when a shell of levels sits at zero energy, the charge jumps by the
    charge of the shell, and the requested charge N0 falls inside the jump,
    so no chemical potential holds it. Here the shell is filled in part
    instead. The shell is the set of BdG levels with |E| < tol, with
    tol = max(width*T, 1e-6/(kappa*Nk)): the levels that the Fermi-Dirac
    weight at T does not turn into a step (width = 40), and at T=0 a floor
    far below the level spacing 1/(kappa*Nk) of the mesh. At T>0 the
    fill is then a shift of the chemical potential at T inside the shell,
    which holds N0 whenever the charge of the shell can, and at T=0 it
    fills the degenerate levels at zero energy in part. A state whose
    Fermi level falls between two levels further apart than the shell at
    T=0 has no level to fill there and keeps its charge error.

    The occupations of the shell are the ones of the chemical potential
    mu + y*Ts to first order, so that the whole range where the
    Fermi-Dirac weight is not a step moves with the chemical potential,
    and "ed" and the triangle, which builds its filled density matrix on
    the same occupations, end in the same state. At each k the levels of
    the shell are grouped in degenerate multiplets (within degeneracy,
    1e-12, the rounding of the energies), each multiplet takes the mean of
    its energies (zero for a multiplet at zero within the rounding, so
    that it and its partner at -k have exactly opposite energies), and the
    shell Hamiltonian sum_m E_m P_m - y*Ts*Q is diagonalized, with P_m the
    projector of the multiplet, Q = V^dag tau_z V the charge in the shell
    (tau_z = P_e - P_h) and Ts = tol/width the smearing (T, or the floor
    at T=0). Its eigenvectors get the Fermi-Dirac occupations of their
    eigenvalues at Ts, and y is set so that the trace of the electron
    block, get_charge_bdg(dm), is exactly N0. The shell Hamiltonian is
    built from the projectors, so the filled density matrix depends only
    on the shell, not on the eigenbasis the diagonalization picks inside a
    multiplet. In a multiplet at zero energy, as the star of the Zeeman
    state, the vectors of charge 1 get one occupation f and their
    partners, of charge -1, 1 - f. The partner of a vector at k is at -k
    with the opposite energy and charge, so the filled density matrix
    stays particle-hole symmetric. A shell whose levels are split by more
    than Ts keeps them in the order of their energies. A single f for the
    whole shell does not: on the chain with V1=1 at half filling from a
    ferromagnetic guess (nk=20), whose half filled shell at mu has to
    split, it ended 5e-3 above the normal state. The k-points of the
    shell are handled in groups of the same number of levels, each group
    with one batched diagonalization.

    The shell is armed (start returns True) only when the pairing
    amplitude of the Hamiltonian, pairing (the largest anomalous entry, set
    by BdGFermiLevel.shift), is below the smearing Ts, or when the window
    of the offset, window (also set by shift), is narrower than the shell
    at T=0, floor times the level spacing. This is the case when the
    pairing has died out or was never there, and then the levels of the
    shell are states of one charge, which the first-order shift of the
    chemical potential treats exactly. The second condition does not
    depend on T and is the one that matters at low T, since in the Zeeman
    state (U=-2, B=0.3, nk=16) the paired charge jumps while the pairing
    is still about 1e-4. While the pairing lives, the offset of
    BdGFermiLevel is what holds the charge: filling the shell broke the
    ferromagnetic triplet chain (nk=6, Delta=1.73), whose level at the
    node k=1/2 converges to mu, since once filled the mean field pushed it
    0.18 away and the loop went round a
    cycle of 22 iterations. The gate went through three versions before
    this one. The window alone, which closes as Delta^3, armed live
    states: against the shell, 40 T, the s-wave state with U=-1 at T=1e-2
    (Delta=0.025) in every iteration, and against Ts the one with U=-0.5
    at nk=32 and T=1e-3 (Delta=3.1e-3), whose energy then moved by 6e-7.
    The pairing alone, against Ts or 1e-8 times the bandwidth, let Broyden
    mixing without its restart go round the gate in the Zeeman state, 300
    iterations without convergence with the pairing between 7e-8 and
    7e-6; with the window it converges in 51. So the pairing is compared
    with Ts, and the window only with the shell at T=0, which is far
    below any live pairing. A density matrix that is not armed is
    exactly the one of before, on the device route too.

    An armed shell is filled when the density matrix misses N0 by more
    than held electrons per cell, so that a shell that holds its charge
    already, as the triangle of the chain above with its own weights, is
    left alone, and when N0 lies strictly between the charges of the shell
    emptied and filled in charge (y to minus and plus infinity), so that
    the shell can hold it. test(dm) says whether this holds. A first
    version also asked for a jump of the charge, the charge of the levels
    within 5 Ts larger than 10 times the one a smooth density of states
    puts there, to keep gapped states unchanged, which the arming does
    now. That test went round a cycle of two iterations in the Zeeman
    state at T=1.4e-3 to 1.6e-3: the jump was 11.8 and 7.8 times the
    smooth charge in turn, the fill fired every second iteration, its
    Hartree term moved the star relative to the window of 5 T, and the
    loop did not converge in 1000 iterations.

    A fill also gives correction, (1/2) Tr H (rho_filled - rho) per unit
    cell, with rho the density matrix before the fill and H the
    Hamiltonian it was built from, the change of the band energy made by
    the fill. The mean field adds it to the step band energy of the
    library, which is what a normal state reports at every T. It is
    identically zero when the shell is not filled, so a shell that is
    armed and never filled reports exactly the energy of before, and at
    the start of the fill it starts from the charge error that triggers
    it, 1e-12 per cell, so the energy has no jump there and dE/dN0 is the
    chemical potential. A first version reported Tr H rho of the density
    matrix whenever the shell was armed, which changed the convention at
    the gate where nothing physical happens: the s-wave state with U=-0.5
    at nk=32 with "ed" is armed at T=1.4e-3 with Delta=7.6e-4 alive, and
    its energy jumped by 6.1e-6 between T=1.3e-3 and 1.4e-3.

    The fill moves the chemical potential by mu = y*Ts inside the shell,
    which the mean field adds to the Fermi level of the Hamiltonian it
    returns, shifted by it, so that the Hamiltonian and its density matrix
    describe the same state.

    Use: armed = start(h,T,nkpoints) before a density matrix, and when
    armed, collect(ks,es,vs,occ) on the eigenpairs of every batch (only
    the k-points with levels in the shell are kept), and fill(dm) at the
    end.

    fill(dm,add=...) takes the routine that adds the change of the fill
    to the density matrix, for one that is not a dense matrix per
    direction: the ultracell keeps only the entries the mean field reads,
    and adds the change there (ultracelltk.meanfield.shell_adder), with
    the vectors of the shell on the orbitals of the supercell. The
    occupations, the energy and the chemical potential are the same."""
    width = 40. # the shell is |E| < width*T
    floor = 1e-6 # at T=0, the shell in units of the level spacing
    qzero = 1e-10 # a smaller |q| is a level with no charge
    held = 1e-12 # a charge error per cell below this is held already
    degeneracy = 1e-12 # levels closer than this are one multiplet

    def __init__(self,charge0):
        self.charge0 = charge0 # electrons per cell, as BdGFermiLevel
        self.kappa = None # dN/dmu per cell, set by BdGFermiLevel.shift
        self.pairing = 0. # the pairing amplitude, set by BdGFermiLevel.shift
        self.window = 0. # the window of the offset, set by BdGFermiLevel.shift
        self._reset()

    def _reset(self):
        self.fired, self.fraction, self.mu = False, None, 0.
        self.levels, self.groups = [], []
        self.correction = 0. # the change of the band energy made by the fill

    def start(self,h,T,nkpoints):
        """Before the density matrix of h on a mesh of nkpoints, at T.
        Returns whether the shell is armed, the pairing being dead; if not,
        the density matrix is computed as if there were no shell"""
        self._reset()
        self.nkpoints = nkpoints
        spacing = 1./(self.kappa*nkpoints) # mean level spacing at mu
        self.tol = max(self.width*T,self.floor*spacing)
        self.ts = self.tol/self.width # the smearing of the shell
        if self.pairing>=self.ts and self.window>=self.floor*spacing:
            return False # the pairing lives, the offset holds the charge
        # tau_z on the Nambu orbitals, +1 on the electrons (4i and 4i+1)
        # and -1 on the holes, as pairing_amplitude reads them: the
        # diagonal of 2 P_e - 1, without the matrix of P_e, which for a
        # sparse supercell would be a dense one of its size
        self.tau = np.where(np.arange(h.intra.shape[0])%4<2,1.,-1.)
        return True

    def held_already(self,dm):
        """Whether dm holds charge0 already, so that it is not filled"""
        return abs(get_charge_bdg(dm)-self.charge0)<=self.held

    def restart(self):
        """Forget the batches, to collect a density matrix again"""
        self.levels, self.groups = [], []

    def collect(self,ks,es,vs,occ):
        """Keep the shell of a batch: es (nb,n), vs (nb,n,n) with the
        eigenvectors as columns, occ (nb,n) the occupations the density
        matrix was built with, in [0,1]"""
        es = np.asarray(es)
        for ik in np.nonzero(np.any(np.abs(es)<self.tol,axis=1))[0]:
            s = np.abs(es[ik])<self.tol
            self.levels.append((np.array(ks[ik],dtype=float),
                np.array(es[ik][s]),vs[ik][:,s],np.array(occ[ik][s])))

    def _multiplets(self,es):
        """es (g,m), sorted along the rows, replaced by the mean of their
        multiplet, and by zero within the rounding of it"""
        g,m = es.shape
        cut = np.diff(es,axis=1)>=self.degeneracy # a new multiplet
        label = np.concatenate([np.zeros((g,1),dtype=int),
            np.cumsum(cut,axis=1)],axis=1)+m*np.arange(g)[:,None]
        total = np.bincount(label.ravel(),weights=es.ravel(),minlength=g*m)
        count = np.bincount(label.ravel(),minlength=g*m)
        out = (total/np.maximum(count,1))[label]
        out[np.abs(out)<self.degeneracy] = 0.
        return out

    def _group(self):
        """the levels of the shell in groups of k-points with the same
        number of levels: ks (g,3), es, em (g,m), vs (g,n,m), occ (g,m),
        Q (g,m,m)"""
        self.groups = []
        sizes = np.array([len(l[1]) for l in self.levels])
        for m in np.unique(sizes):
            ls = [self.levels[i] for i in np.nonzero(sizes==m)[0]]
            ks = np.array([l[0] for l in ls])
            es = np.array([l[1] for l in ls])
            vs = np.array([l[2] for l in ls])
            occ = np.array([l[3] for l in ls])
            Q = np.matmul(np.transpose(vs.conj(),(0,2,1)),
                    self.tau[:,None]*vs) # V^dag tau_z V
            Q = np.ascontiguousarray(Q)
            self.groups.append((ks,es,self._multiplets(es),vs,occ,Q))

    def _charges(self,q):
        """electron weights of the levels of negative and positive charge"""
        w = (1.+q)/2.
        return (np.sum(w*(q<-self.qzero)),np.sum(w*(q>self.qzero)))

    def test(self,dm):
        """Whether fill(dm) fills the shell"""
        from scipy.special import expit
        if len(self.levels)==0: return False # no level at zero energy
        if self.held_already(dm): return False
        n = get_charge_bdg(dm)
        nk = float(self.nkpoints)
        self._group()
        old, c0, c1 = 0., 0., 0.
        for (ks,es,em,vs,occ,Q) in self.groups:
            old += np.sum(occ*np.real(np.einsum("gmm->gm",Q)+1.)/2.)/nk
            q,R = np.linalg.eigh(Q)
            a,b = self._charges(q)
            c0 += a/nk # emptied in charge, the vectors of q<0 are filled
            c1 += b/nk # and filled in charge, the vectors of q>0
            for ig in np.nonzero(np.any(np.abs(q)<=self.qzero,axis=1))[0]:
                z = np.abs(q[ig])<=self.qzero # no charge: the occupation
                Rz = R[ig][:,z] # of their energies at any y
                e = np.linalg.eigvalsh(Rz.conj().T@(em[ig][:,None]*Rz))
                c = np.sum(expit(-e/self.ts)*(1.+q[ig][z])/2.)/nk
                c0, c1 = c0+c, c1+c
        # the charge of dm without its shell, to which a fill adds the
        # charge of the filled shell, _occupations(y)[1]; c0 and c1 are
        # the totals with the shell emptied and filled in charge
        self.base = n-old
        self.c0, self.c1 = c0+self.base, c1+self.base
        return bool(self.c0<self.charge0<self.c1) # the shell can hold N0

    def _occupations(self,y):
        """Rotations, occupations and charge per cell of the shell at y"""
        from scipy.special import expit
        out, charge = [], 0.
        for (ks,es,em,vs,occ,Q) in self.groups:
            m = es.shape[1]
            lam,R = np.linalg.eigh(em[:,:,None]*np.eye(m)/self.ts-y*Q)
            on = expit(-lam) # Fermi-Dirac at the smearing ts
            q = np.real(np.einsum("gmi,gmn,gni->gi",R.conj(),Q,R))
            charge += np.sum(on*(1.+q)/2.)/self.nkpoints
            out.append((R,on))
        return out,charge

    def add_dense(self,dm,ks,B,c):
        """Add the change of the fill to the dense density matrix dm,
        {d: (n,n)}: sum_s c_s exp(2 pi i k_s.d)/Nk conj(B[i,s]) B[j,s],
        with B (n, g l) the vectors of g k-points ks as columns, l of
        them per k-point, and c (g,l) the change of their occupations"""
        nk = float(self.nkpoints)
        for d in dm:
            ph = np.exp(2j*np.pi*(ks@np.array(d,dtype=float)))/nk
            dm[d] = dm[d]+(B.conj()*(c*ph[:,None]).reshape(-1))@B.T

    def fill(self,dm,add=None):
        """Fill the shell in part so that dm holds charge0, if test(dm)
        passes; dm is changed in place and returned. Sets correction,
        (1/2) Tr H (rho_filled - rho), the change of the band energy.
        add(dm,ks,B,c) adds the change of the density matrix, add_dense
        by default; a density matrix that is not a dense matrix per
        direction gives its own, and only needs the electron diagonal of
        dm[(0,0,0)] to be read by get_charge_bdg"""
        if not self.test(dm): return dm
        from scipy.optimize import brentq
        nk = float(self.nkpoints)
        # the charge after the fill minus N0. It goes from c0 - N0 < 0 at
        # y to minus infinity to c1 - N0 > 0 at plus infinity, so test()
        # guarantees the bracket. Adding c0 instead of base counted the
        # charge of the emptied shell twice, which lands on N0 minus that
        # charge when the shell vectors carry a fractional charge
        def error(y): return self._occupations(y)[1]+self.base-self.charge0
        b = 2.*self.width # every level of the shell is within width*ts
        while error(-b)>=0. or error(b)<=0.: # q below 1 needs more
            b *= 4.
            if b>1e12: return dm # the charge of the shell is too small
        y = brentq(error,-b,b,xtol=1e-14,rtol=1e-14,maxiter=500)
        if add is None: add = self.add_dense
        change = 0.
        for ((ks,es,em,vs,occ,Q),(R,on)) in zip(self.groups,
                self._occupations(y)[0]):
            ws = np.matmul(vs,R) # eigenvectors at y
            change += np.sum(on*np.einsum("gm,gmn->gn",es,np.abs(R)**2))
            change -= np.sum(occ*es)
            # the change of the density matrix, the new occupations of ws
            # minus the old ones of vs, as one product over the k-points
            # and the levels: B holds the vectors as columns (n, 2 g m).
            # A three-operand einsum did this as one loop without BLAS,
            # 12 times slower at n = 160, and the whole fill 6 times
            # (future_development/tetrahedron_density_matrix.md)
            n = vs.shape[1]
            B = np.concatenate([ws,vs],axis=2).transpose(1,0,2).reshape(n,-1)
            c = np.concatenate([on,-occ],axis=1) # (g, 2m)
            add(dm,ks,B,c)
        self.correction = change/nk/2. # the band energy is half the trace
        self.fired, self.mu = True, y*self.ts
        self.fraction = (self.charge0-self.c0)/(self.c1-self.c0) # filled
        return dm

    def move_fermi(self,h):
        """Add the shift of the chemical potential of the last fill to the
        Fermi level of h, shifting h by it, so that h and the filled
        density matrix describe the same state; nothing when not filled"""
        if not self.fired: return h
        h.shift_fermi(-self.mu)
        h.fermi = h.fermi + self.mu
        return h



def finite_difference_compressibility(mu_of,filling,nstates,df=0.05,T=0.,
        full=False):
    """dN/dmu of a normal state around filling, from two Fermi levels,
    mu_of(filling+df) and mu_of(filling-df), with nstates electron states
    per cell: 2*df*nstates/dmu. T is the temperature of the search mu_of.

    On a coarse mesh one level can hold a wide range of fillings: on the
    triangular lattice at nk=8 the level E=-2, hit by many points of an
    even mesh, holds every filling from below 0.1 to above 0.3. Both
    searches then return the same energy, and a difference clipped to
    1e-6 gave kappa=2e5 instead of about 1, so the offset of
    BdGFermiLevel moved by 3e-7 per iteration, the loop took that crawl
    for convergence, and the paired state held 0.516 electrons per cell
    for a requested 0.4 (bug_audit_6.md). So the window doubles while the
    difference is at most resolved = max(1e-6, 10*T), up to
    0.99*min(filling,1-filling). The scale is 10*T and not 1e-6 alone
    because the search at T does not return one energy for one level: it
    returns the chemical potential that holds the filling with the
    Fermi-Dirac weight, and two fillings inside one level are held by two
    chemical potentials a few T apart (1.5 T on the case above). With
    the threshold at 1e-6 the widening stopped above T of about 3e-7, and
    the case above held 0.5156 electrons again at T=1e-6. Where the first
    difference is above resolved the result is the one of a single window
    of df, bit for bit. A level that holds even the widest window gives
    the difference clipped to resolved.

    full=True returns (kappa, df, dmu, resolved), with df the half-width
    of the window that was used and dmu the difference of the two levels
    before the clip, which BdGFermiLevel reads to say what held the charge
    when the loop cannot hold it"""
    resolved = max(1e-6,10.*T) if T is not None else 1e-6
    dfmax = 0.99*min(filling,1.-filling) # filling +- df stays inside (0,1)
    df = min(df,filling/2.,(1.-filling)/2.)
    if df<=0.: # empty or full, nothing to hold
        return (1.0,df,np.inf,resolved) if full else 1.0
    while True:
        dmu = mu_of(filling+df) - mu_of(filling-df)
        if dmu>resolved or df>=dfmax: break
        df = min(2.*df,dfmax) # both on one level: a wider window
    kappa = 2.*df*nstates/max(dmu,resolved) # clipped: one level holds it all
    return (kappa,df,dmu,resolved) if full else kappa


class BdGFermiLevel:
    """The Fermi level of a Bogoliubov-de Gennes mean field at a fixed
    filling, found on the charge of the paired state itself.

    The Fermi level that holds `filling` in the normal state (the
    electron-only Hamiltonian, spectrum.normal_fermi4filling) does not hold it
    in the paired state: for U=-2 at filling 0.3 on the square lattice the
    paired state holds 0.606 electrons per cell instead of 0.600. So the
    chemical potential is written as mu = mu_n + x, with mu_n the Fermi
    level of the normal state of the current Hamiltonian (search(h,filling),
    the search of the integration in use) and x an offset that is one more
    unknown of the self-consistent loop. Each density matrix gives the
    charge N of the paired state (get_charge_bdg), and the offset of the
    next iteration is x - gain*damping*(N-N0)/kappa, with N0 the requested
    charge and kappa the compressibility dN/dmu of the normal state at the
    first Hamiltonian. This is one step per iteration and no extra density
    matrix; the loop holds the size of the step (residual) to its tolerance
    together with the change of the mean field, so at convergence a gapped
    paired state holds N0, as long as kappa is of the size the bands give:
    a kappa far too large makes every step smaller than the tolerance, and
    the loop stops on a crawl with the charge off (see
    finite_difference_compressibility for the case that did this). A
    mixing solver takes x as one more entry of its vector.

    Writing mu around mu_n rather than on its own keeps the uniform
    Hartree shift, which moves mu_n, out of the offset. The offset is also
    clipped to a window |x| <= 2 Delta^3/(Delta^2 + Delta_s^2), with Delta
    the pairing amplitude of the Hamiltonian (the largest entry of its
    anomalous blocks) and Delta_s = small*W, W = (electron states)/kappa an
    energy scale of the bands. So the window is 2 Delta for a sizable
    pairing, and closes as Delta^3 when the pairing dies out: a Hamiltonian
    with no pairing gets exactly the Fermi level of the normal state, as
    before. The gain halves each time the charge error changes sign, down
    to gain_min, and grows back by regain up to 1 while it does not. This
    matters for a Nambu Hamiltonian whose state has no gap on the mesh (no
    pairing, a pairing that dies out, a Bogoliubov Fermi surface, or a gap
    the mesh does not resolve): there the charge is a staircase in mu (the
    triangle density matrix of a BdG Hamiltonian is the step one of exact
    diagonalization, see dmtk/simplexdm.py), so the offset may have to sit
    on a level, where the smearing T makes the charge continuous, or no
    offset may hold N0 at all. The halving gain lets the offset settle on a
    level instead of oscillating around it. The step gives up, and sets
    the offset to zero for the rest of the loop, which is then the loop
    with the Fermi level of the normal state as before, in two cases: when
    the window has held the step patience times in a row, and when the
    error has changed sign flip_patience times at the smallest gain (errors
    below flip_floor are not counted, they are the noise of the
    interpolation of qtci). A state with a gap settles long before. When
    the step gives up the loop ends with a charge error, which stays in
    error, and since the charge is part of the convergence of the loop
    (scftk/convergence.py) the loop is not converged; held_message says
    what held the offset, which step records in held: "window" when the window held the step (or, for the
    solvers below, the step was clipped or longer than the whole window),
    "flips" when the plain loop gave up on the changes of sign, None when
    nothing held it and the offset was only moving by small steps.

    The halving gain, the damping and the give-up are a history of the
    loop, so they belong to the plain loop only. A quasi-Newton solver
    (Broyden mixing, the scipy solvers) takes the offset as one more entry
    of its vector and fits a model of the map from that vector to the next
    one, which only works if the map is a function of the vector. With the
    gain inside, the same trial vector gave a different step at each call:
    for a d-wave state from V1=-2 with U=1 at filling 0.4 on the square
    lattice the gain moved between 1 and 0.18 in one Broyden run, which
    then needed 48 iterations. So those solvers call step with
    adaptive=False, a step that depends only on the Hamiltonian and the
    offset: the Newton step -(N-N0)/kappa, clipped to the window, and zero
    when it is longer than the whole window, 2*bound, since then no offset
    in the window holds the charge on the linear estimate. This last rule
    replaces the give-up for the solvers. In a state whose pairing dies
    out, the charge error is a staircase of order one k-shell while the
    window closes as Delta^3, so the step soon becomes longer than the
    window and the offset stays at zero, the Fermi level of the normal
    state, which is where the give-up of the plain loop ends too. The
    d-wave state above needs 20 iterations with it.

    No offset holds N0 in a state with no gap on the mesh, since N0 falls
    inside a jump of the staircase. That jump is the shell of levels at
    zero energy, and the density matrices of "ed", "triangle" and the
    ultracell (ultracelltk.meanfield.SparseBackend.fill_shell) fill it
    in part when they are given shell, the ShellFilling of this object:
    the shell is occupied at a chemical potential shifted inside it, set
    so that the charge is exactly N0, which in a shell degenerate at zero
    energy gives the occupations f and 1-f to its two charges (see
    ShellFilling). It fires only when the density matrix misses N0 and
    the shell can hold it, so a state that holds its charge already does
    not change, and only once the pairing is
    below the smearing of the shell, or its window below the shell at
    T=0, so that while the pairing lives the offset alone holds the
    charge. With it the Zeeman state below (U=-2 at
    filling 0.3 with a field 0.3 that kills the pairing) holds N0 to 1e-16
    instead of ending with the error of one k-shell, 1.6e-3 per cell at
    nk=16, and "ed" and the triangle give the same energy and Fermi level.
    The step itself is unchanged: there N - N0 is zero, so the offset
    stays where it is.

    A loop that cannot hold the charge because kappa is far too large is
    refused. The step of the offset is about (N-N0)/(2 kappa), so a kappa
    that comes from a few degenerate levels of the mesh, and not from the
    bands, makes every step smaller than the tolerance while the charge
    stays off. The loop then stops on that crawl as if converged, or
    drifts until maxiter. Two cases give such a kappa on a coarse mesh:
    one level that holds every filling of the widest window of
    finite_difference_compressibility, and a shell of levels split by more
    than its threshold but far less than the bands. On the triangular
    lattice at nk=8 the level E=-2, split by 1e-5 with a hopping
    anisotropy, gave kappa=3.4e4 and an offset that moved by 1.7e-6 per
    iteration against a tolerance of 1e-5, with the charge 0.115
    electrons per cell off after 300 iterations. A split of 1e-4 gave a
    step of 1.7e-5, above the tolerance, so the loop drifted until maxiter
    instead. In both cases the loop is not converged, since the density
    matrix must hold N0 to the tolerance in total (scftk/convergence.py),
    and held_message says what held the charge and what the user can do:
    a finer k-mesh, a temperature a few times the splitting of the shell
    (with the split above, T=2e-6 still misses and T=1e-5 holds the
    charge, since the shell spans 4e-5 and the wider window reaches more
    of it), or a fixed chemical potential. T is the temperature of search,
    for the threshold of the finite difference.

    compressibility, if given, is a function kappa(h) that replaces the
    finite difference of compressibility() for kappa; the ultracell gives
    it from all the levels of the lattice-periodic part of the electrons
    (ultracelltk.meanfield.SparseBackend.normal_compressibility).

    start, if given, is a function start(h,filling) that replaces search
    for mu_n in shift, while the compressibility keeps search. The loops
    pass spectrum.bdg_start, which holds the charge of the filling itself,
    a fraction of a state included, with the Fermi-Dirac weight at T, so
    that a state whose pairing dies has the Fermi level and the energy of
    the normal loop. The search of the compressibility rounds the count to
    whole states: two levels that hold a fraction can be 20 T apart on one
    level of the mesh, a kappa far too large.

    Use: shift(h,x) on each Hamiltonian before its density matrix (it sets
    h.fermi), then step(x,dm) for the offset of the next iteration, which
    also leaves the charge error N-N0 in error and the size of the step in
    residual. Pass shell to the density matrix, add shell.correction to
    the band energy of the last Hamiltonian, and shift that Hamiltonian
    with shell.move_fermi."""
    damping = 0.5 # with kappa off by up to a factor 4 the step still converges
    # the pairing moves the Fermi level by roughly Delta^2/W, so a window of
    # 2 Delta is generous (U=-2 at filling 0.3: Delta=0.21, x=-0.03; U=-6 at
    # filling 0.1: Delta=1.38)
    bound_factor = 2.
    halve = 0.5 # factor of the gain when the error changes sign
    regain = 1.5 # growth of the gain while the error keeps its sign
    small = 1e-3 # a pairing below small*W closes the window
    patience = 8 # steps in a row held by the window, to give up
    flip_patience = 8 # changes of sign at the smallest gain, to give up
    gain_min = 1./64. # the smallest gain
    flip_floor = 1e-6 # smaller errors are noise, and their signs not counted
    # two Fermi levels of the finite difference closer than this are a
    # shell of levels of the mesh, not the bands, for held_message only, in
    # units of the largest hopping
    shell_scale = 1e-3

    def __init__(self,h,filling,search,compressibility=None,T=0.,
            start=None):
        from ..multicell import energy_unit
        self.unit = energy_unit(h) # makes a charge an energy, for tol
        self.filling = filling
        self.search = search # search(h,filling): Fermi level of the normal state
        # start(h,filling): the mu_n that shift writes mu = mu_n + x from,
        # the search when None; spectrum.bdg_start holds a fraction of a
        # state, and compressibility keeps the search, which rounds
        self.start = search if start is None else start
        self.T = T # the temperature of search
        # (df, dmu, resolved) of the finite difference of compressibility(),
        # for held_message; None when kappa came from kappa_of
        self.window = None
        # kappa(h), dN/dmu of the normal state of h, when the integration
        # gives it itself (the ultracell, whose windowed search may not
        # reach filling +- df); otherwise compressibility() below
        self.kappa_of = compressibility
        self.charge0 = filling*(h.intra.shape[0]//2) # electron states per cell
        self.kappa = None # set on the first Hamiltonian
        self.bound = 0. # the window of the last Hamiltonian
        self.x = 0. # the offset the last Hamiltonian was shifted by
        self.error = 0.
        self.residual = 0.
        self.gain, self.last = 1., None
        self.flips, self.clipped, self.frozen = 0, 0, False
        # what held the offset at the last step, for held_message: "window",
        # "flips" or None, in the plain loop and for the solvers alike
        self.held = None
        # the partly filled shell of a gapless state, which the density
        # matrices of "ed", "triangle" and the ultracell take as shell=
        self.shell = ShellFilling(self.charge0)

    def compressibility(self,h,df=0.05):
        """dN/dmu of the normal state of h around the requested filling,
        from two Fermi searches, see finite_difference_compressibility:
        a window of 2*df in filling, widened while both searches land on
        the same level of the mesh"""
        kappa,df,dmu,resolved = finite_difference_compressibility(
                lambda f: self.search(h,f),self.filling,
                h.intra.shape[0]//2,df=df,T=self.T,full=True)
        self.window = (df,dmu,resolved)
        return kappa

    def shift(self,h,x):
        """Shift h by the chemical potential mu_n + x, with x clipped to
        the window of the pairing amplitude of h"""
        mu = self.start(h,self.filling)
        if self.kappa is None:
            if self.kappa_of is None: self.kappa = self.compressibility(h)
            else: self.kappa = self.kappa_of(h)
            self.shell.kappa = self.kappa
        d = pairing_amplitude(h)
        dmin = self.small*(h.intra.shape[0]//2)/self.kappa # small, in units of W
        self.bound = self.bound_factor*d*d**2/(d**2+dmin**2)
        self.shell.pairing = d # the shell waits for the pairing to die
        self.shell.window = self.bound
        self.x = float(np.clip(x,-self.bound,self.bound))
        if self.frozen: self.x = 0. # given up, see step
        h.fermi = mu + self.x
        h.shift_fermi(-h.fermi)
        return h

    def step(self,x,dm,adaptive=True):
        """Offset of the next iteration, from the density matrix of the
        Hamiltonian shift(h,x) gave. adaptive=False is the step of the
        quasi-Newton solvers, which depends only on x and dm: no gain, no
        damping and no give-up (see the class docstring)"""
        self.error = get_charge_bdg(dm) - self.charge0
        if not adaptive: # the map of x and dm alone, for a solver
            dx = -self.error/self.kappa # the Newton step of the offset
            # longer than the window: no offset in it holds the charge,
            # wherever x is, so the Fermi level of the normal state
            if abs(dx)>2.*self.bound: xnew, self.held = 0., "window"
            else:
                xnew = float(np.clip(self.x+dx,-self.bound,self.bound))
                self.held = "window" if abs(self.x+dx)>self.bound else None
            self.residual = abs(xnew-x)
            return xnew
        if self.last is not None: # halve on a change of sign, else grow
            if self.last*self.error<0.:
                # a change of sign at the smallest gain is no progress
                if self.gain<=self.gain_min and \
                        min(abs(self.last),abs(self.error))>self.flip_floor:
                    self.flips += 1
                self.gain = max(self.gain_min,self.halve*self.gain)
            else: self.gain = min(1.,self.regain*self.gain)
        self.last = self.error
        if self.flips>=self.flip_patience and not self.frozen:
            self.frozen, self.held = True, "flips" # given up on the signs
        if self.frozen: xnew = 0. # the Fermi level of the normal state
        else:
            xnew = self.x - self.gain*self.damping*self.error/self.kappa
            if abs(xnew)>self.bound: self.clipped += 1 # held by the window
            else: self.clipped = 0
            self.held = "window" if self.clipped>0 else None
            xnew = float(np.clip(xnew,-self.bound,self.bound)) # the window
            if self.clipped>=self.patience: # the charge is out of reach
                self.frozen, xnew = True, 0.
        self.residual = abs(xnew-x)
        return xnew

    def blind(self,maxerror):
        """Whether the offset crawls: nothing held it, the gain is whole,
        the charge, times the largest hopping, is off by more than 100 times
        maxerror and the last
        step was below maxerror. The step was then small because kappa is
        far too large, and the loop cannot hold the charge (see the class
        docstring)"""
        return (abs(self.error)*self.unit>100*maxerror and self.held is None and
                self.kappa is not None and self.gain>=1. and
                self.residual<maxerror)

    def charge_miss(self,maxerror):
        """|N-N0| of the last density matrix, times the largest hopping of
        the bare Hamiltonian (an energy, as tol), which the plain loops hold to
        maxerror together with the change of the field and the step of
        the offset, so that a step that has settled while the charge has
        not does not end the loop. Zero when the charge is out of reach,
        once the step gave up or while the offset crawls (blind): the
        loop then stops on its field, and the charge, checked again after
        the loop (scftk/convergence.py), makes it not converged"""
        if self.frozen or self.blind(maxerror): return 0.
        return abs(self.error)*self.unit

    def cause(self,maxerror):
        """What held a loop that ends with the charge off, for
        convergence.check_charge: "paired" when the chemical potential
        could not hold it (the window, the changes of sign, a crawl of the
        offset, or a kappa set by a shell of levels far below the bands),
        whatever the loop did, so that held_message is the message, and
        "charge" otherwise, a loop that only needed more iterations"""
        if self.frozen or self.held is not None or self.blind(maxerror):
            return "paired"
        if self.window is not None and self.window[1]<self.shell_scale*self.unit:
            return "paired" # a level, or a shell, of the mesh
        return "charge"

    def held_message(self):
        """What held the charge of the paired state when the loop ends
        without it, and what the user can do, for the message of
        convergence.require_converged: the window of the pairing amplitude
        (held "window"), the changes of sign of the charge error at the
        smallest gain ("flips"), or, when nothing held the offset (None),
        the compressibility kappa, which a level of the mesh that holds
        the widest window, or a shell of levels split far below the bands,
        makes far too large, so that every step of the offset is tiny"""
        mu = "or a fixed chemical potential, fermi= in place of filling="
        gapless = ("Use a finer k-mesh (nk=), a temperature T of about the "
                "spacing of the levels of the mesh at the Fermi energy, "+mu)
        if self.held=="window":
            return ("The offset of the chemical potential was held by the "
                    "window of the pairing amplitude, |x| <= %.3g, which "
                    "closes as the pairing dies out, so no offset in it "
                    "holds the charge on this mesh. "%self.bound+gapless)
        if self.held=="flips":
            return ("The charge error kept changing sign at the smallest "
                    "step of the offset of the chemical potential, which is "
                    "what a charge with a jump at the requested filling "
                    "does, a state with no gap on the mesh. "+gapless)
        if self.kappa is None: # no Hamiltonian was shifted
            return "The chemical potential was never set. "+gapless
        what = ("The offset of the chemical potential moved by %.1e in the "
                "last iteration, with a compressibility of the normal state "
                "kappa = %.3g electron states per unit energy. "
                %(self.residual,self.kappa))
        if self.window is None: # kappa from the integration itself
            return what+("Use a finer k-mesh (nk=), a larger smearing, "+mu)
        df,dmu,resolved = self.window
        f1,f2 = self.filling-df,self.filling+df
        if dmu<=resolved: # one level across the widest window
            return what+("It comes from one level of the mesh, which holds "
                    "every filling from %.3g to %.3g, and not from the "
                    "bands. Use a finer k-mesh (nk=), "%(f1,f2)+mu)
        if dmu<self.shell_scale*self.unit: # a shell far below the bands
            return what+("The Fermi levels of the normal state at the "
                    "fillings %.3g and %.3g differ by only %.1e, a shell of "
                    "levels of the mesh split by about that much, so kappa "
                    "comes from the shell and not from the bands. Use a "
                    "finer k-mesh (nk=), a temperature T a few times larger "
                    "than that splitting, so that the finite difference "
                    "widens past the shell, "%(f1,f2,dmu)+mu)
        return what+("Try a larger maxiter or a smaller mix, a finer k-mesh "
                "(nk=), "+mu)



def pairing_amplitude(h):
    """Largest modulus of the anomalous (electron-hole) blocks of the
    hoppings of a Nambu Hamiltonian, onsite and between cells. The Nambu
    spinor of site i is (4i, 4i+1) for the electrons and (4i+2, 4i+3) for
    the holes, so the anomalous block is read with these indices, without
    the reordering of superconductivity.get_eh_sector, which densified and
    permuted every hopping at each call (12% of an iteration of the s-wave
    loop at nk=16, a quarter of BdGFermiLevel.shift). A sparse block is
    read on its stored entries, so a large sparse Hamiltonian builds no
    dense matrix"""
    from scipy.sparse import issparse
    i = np.arange(h.intra.shape[0]//4) # Nambu sites
    e = np.concatenate([4*i,4*i+1]) # electrons
    o = np.concatenate([4*i+2,4*i+3]) # holes
    out = 0.
    for m in h.get_dict().values():
        a = m[e,:][:,o]
        if issparse(a):
            if a.nnz>0: out = max(out,float(abs(a).max()))
        else: out = max(out,float(np.max(np.abs(np.asarray(a)))))
    return out


def loop_error(tol):
    """Error of the mean field of a loop converged to tol. The loop stops
    when the mean field changes by less than tol in one iteration, and the
    distance to the solution is that change over one minus the contraction
    of the loop, a factor that grows on approaching a transition. In the
    paramagnetic state of the Kane-Mele model with a Hubbard U (spin-orbit
    coupling 0.1, antiferromagnetic above U=2.9), the largest element of the
    part of the mean field that breaks time reversal, H-THT^-1, is 1 tol at
    U=1.5, 14 tol at U=2.7 and 74 tol at U=2.85, for any tol. The error is
    taken as 10 tol, and has_time_reversal_symmetry allows 10 times it"""
    return 10*tol


def record_loop_state(h,tol):
    """Write in h, the Hamiltonian a mean-field loop converged, what its
    state is, next to the name of its integration (h.integration):

    - h.condensate: whether the loop ended with a condensate, a Nambu
      Hamiltonian with a pairing above the threshold of
      chitk.channelchi.is_superconducting. False for a loop without the
      Nambu spinor, and for a Nambu loop above its critical temperature or
      with a repulsive interaction, whose pairing ends at the residual of
      its tolerance. A pairing added to h afterwards is then set by hand.
      An embedded cell has the condensate of its crystal too.
    - h.energy_cut: whether the density matrix of the loop kept only the
      states inside an energy cut, which is the ultracell with emax= or
      window= (ultracelltk.basis.FoldedBasis.has_cut). Without a cut the
      ultracell sums over every state of the supercell, as "ed" does.
    - h.matrix_error: the error of the mean field at the tolerance tol of
      the loop, see loop_error. Read through htk.symmetry.energy_error by
      the checks of time reversal and of the topological invariants; an
      average over a point group does not use it.

    The consumers decide from these and not from the name of the loop
    alone (chitk.channelchi.require_grid_sum). The test of the pairing
    reads the stored entries of a sparse Hamiltonian and builds no dense
    matrix"""
    from ..chitk.channelchi import is_superconducting
    h.matrix_error = loop_error(tol)
    from ..embedding import Embedding
    states = [h]
    if isinstance(h,Embedding): states.append(h.H) # the crystal around it
    h.condensate = bool(h.has_eh and any(is_superconducting(s) for s in states))
    basis = getattr(h,"ultracell_basis",None)
    h.energy_cut = bool(h.integration=="ultracell" and basis is not None
            and basis.has_cut)
