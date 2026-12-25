"""The eigenstates of a tight-binding Hamiltonian in real space.

Every site n carries the orbital phi(r-r_n) = exp(-|r-r_n|/ratomic), and a
state of amplitudes Psi(n) is the function

    Psi(r) = sum_R e^{i k.R} sum_n Psi(n) phi(r-r_n-R)

with the sum over the unit cells R, k.R the phase of the lattice gauge. The
maps are drawn in the plane z=0. Two pieces are here:

- real_space_density evaluates |Psi(r)|^2 on any set of points.
- normalize_levels rescales the states so that the integral of |Psi(r)|^2 over
  one unit cell is the weight of the state on the sites, whatever is drawn.

The integral is over the plane z=0 when the system lies in that plane, and
over the volume otherwise (orbital_overlap). With sites out of the plane a map
is then a cut of a density that is normalized in the volume. An isolated
orbital at the height z is fainter by exp(-2|z|/ratomic). In a crystal the
decay depends on the state, since its component with the wavevector q in the
plane decays with the rate sqrt(1/ratomic^2 + q^2), so a state with a short
wavelength is much fainter. A state that vanishes in the plane adds nothing.
"""
import numpy as np
from numba import jit
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import kv

# lengths in units of ratomic
reach = 20. # the orbitals of a map are cut at this distance, where they are 2e-9
overlap_reach = 40. # and the overlap of two of them at this one

chunk_elements = 10**7 # entries of a matrix held at once


@jit(nopython=True,cache=True)
def _orbitals(centers,rs,ratomic,rcut):
    """The orbital of every center (rows) on every point of rs (columns)"""
    out = np.zeros((len(centers),len(rs)))
    for i in range(len(centers)):
        for j in range(len(rs)):
            d2 = 0.
            for l in range(3): d2 += (centers[i,l]-rs[j,l])**2
            d = np.sqrt(d2)
            if d<rcut: out[i,j] = np.exp(-d/ratomic)
    return out


def _lattice(g):
    """The lattice vectors of the periodic directions, as rows"""
    A = np.array([g.a1,g.a2,g.a3][:g.dimensionality],dtype=float)
    return A.reshape(-1,3)


def _pieces(n,nrows):
    """Slices of n columns, each with chunk_elements entries for nrows"""
    size = max(1,chunk_elements//max(1,nrows))
    return [slice(i,i+size) for i in range(0,n,size)]


def kpoint_blocks(ks):
    """The slices of consecutive states with the same k-point"""
    starts = [0]+[i for i in range(1,len(ks)) if np.any(ks[i]!=ks[i-1])]
    return [slice(i,j) for (i,j) in zip(starts,starts[1:]+[len(ks)])]


def _centers_around(g,rs,rcut):
    """The sites of the crystal that can be closer than rcut to the points rs,
    which are in the cell around the average position: their positions,
    their index in the unit cell and their cell"""
    from ..specialhopping import cells_within
    A = _lattice(g)
    # the points reach half a cell further than the sites of the cell
    extra = np.max(np.linalg.norm(A,axis=1))/2. if len(A)>0 else 0.
    cells = np.array(cells_within(g,rcut+extra))
    r = np.array(g.r,dtype=float)
    centers = (r[None,:,:] + (cells[:,:len(A)]@A)[:,None,:]).reshape(-1,3)
    sites = np.tile(np.arange(len(r)),len(cells))
    cells = np.repeat(cells,len(r),axis=0)
    keep = np.all((centers>np.min(rs,axis=0)-rcut)
                  & (centers<np.max(rs,axis=0)+rcut),axis=1)
    return centers[keep],sites[keep],cells[keep]


def home_cell(g,rs):
    """The points rs translated by lattice vectors to the cell centered at
    the average position of the sites"""
    A = _lattice(g)
    if len(A)==0: return rs
    r0 = np.mean(g.r,axis=0)
    return rs - np.floor((rs-r0)@np.linalg.pinv(A)+0.5)@A


@jit(nopython=True,cache=True)
def _phase_product(factors,cells):
    """The product over the directions d of factors[k,d,cells[c,d]]"""
    out = np.ones((factors.shape[0],len(cells)),dtype=np.complex128)
    for k in range(factors.shape[0]):
        for c in range(len(cells)):
            for d in range(cells.shape[1]):
                out[k,c] *= factors[k,d,cells[c,d]]
    return out


def _cell_phases(ks,cells):
    """exp(i k.R) for every k-point (rows) and cell R (columns). It is the
    product of one phase per direction, which take few different values"""
    ks = np.array(ks,dtype=float).reshape(len(ks),-1)[:,:cells.shape[1]]
    cells = np.array(cells,dtype=np.int64)
    if cells.shape[1]==0: return np.ones((len(ks),len(cells)),dtype=np.complex128)
    nmin = np.min(cells)
    n = np.arange(nmin,np.max(cells)+1)
    return _phase_product(np.exp(2j*np.pi*ks[:,:,None]*n),cells-nmin)


def _bloch_sums(cells,sites,nsites,orbs,ks):
    """sum_R exp(i k.R) phi(r-r_n-R) for every k-point, site n and point, from
    the orbitals orbs of the sites of the crystal (rows)"""
    phases = _cell_phases(ks,cells)
    out = np.zeros((len(ks),nsites,orbs.shape[1]),dtype=np.complex128)
    for n in range(nsites):
        i = np.where(sites==n)[0]
        out[:,n].real = phases[:,i].real@orbs[i]
        out[:,n].imag = phases[:,i].imag@orbs[i]
    return out


def real_space_density(g,rs,ratomic,channels,ks,others=None):
    """|Psi(r)|^2 of every state on the points rs, or with others, the
    amplitudes of a second set of states Phi, Re Psi^*(r) Phi(r), as a
    (number of states,number of points) array.

    channels: the (number of states,number of sites) amplitudes, one array per
    spin or electron-hole component, whose densities are summed.

    |Psi(r)|^2 has the period of the lattice, so every point is evaluated
    in the home cell, and the orbitals needed do not grow with the replicas a
    window shows. For each k-point the orbitals are first summed over the
    cells, with their Bloch phase, and the states are then products of the
    amplitudes with a (number of sites,number of points) matrix"""
    rs = home_cell(g,np.array(rs,dtype=float))
    ks = np.array(ks,dtype=float)
    rcut = reach*ratomic
    centers,sites,cells = _centers_around(g,rs,rcut)
    cells = cells[:,:g.dimensionality]
    blocks = kpoint_blocks(ks)
    out = np.zeros((len(ks),len(rs)))
    for p in _pieces(len(rs),len(centers)): # some points at a time
        orbs = _orbitals(centers,rs[p],ratomic,rcut)
        for bp in _pieces(len(blocks),
                max(len(cells),len(g.r)*orbs.shape[1])): # and k-points
            bs = blocks[bp]
            sums = _bloch_sums(cells,sites,len(g.r),orbs,
                    ks[[b.start for b in bs]])
            for (b,bloch) in zip(bs,sums):
                for (i,v) in enumerate(channels):
                    psi = v[b]@bloch
                    phi = psi if others is None else others[i][b]@bloch
                    out[b,p] += (np.conjugate(psi)*phi).real
    return out


def is_flat(g):
    """True if every site of the crystal is in the plane z=0"""
    return np.max(np.abs(np.array(g.r)[:,2]))<1e-6 and \
            (g.dimensionality==0 or np.max(np.abs(_lattice(g)[:,2]))<1e-6)


def orbital_overlap(g,d,ratomic):
    """The integral of the product of two orbitals at the distances d, the
    measure that normalizes the states. With x = d/ratomic it is

        pi ratomic^2/2 x^2 K_2(x)/2 over the plane z=0, for a flat system
        pi ratomic^3 (1+x+x^2/3) exp(-x) over the volume

    with K_2 the modified Bessel function. For a 0d, 1d or 2d system with sites
    out of the plane the second one is divided by 2 ratomic, the ratio of the
    two at d=0, so that an isolated orbital centered in the plane has the
    same map with both, a density per area. In 3d it is a density per
    volume"""
    x = np.asarray(d)/ratomic
    if g.dimensionality<3 and is_flat(g):
        x = np.maximum(x,1e-6) # the limit of x^2 K_2(x) at zero is 2
        return np.pi*ratomic**2/2.*x**2*kv(2,x)/2.
    f = np.pi*ratomic**3*(1.+x+x**2/3.)*np.exp(-x)
    return f if g.dimensionality==3 else f/(2.*ratomic)


def _overlap_table(g,ratomic):
    """The overlaps of the orbitals closer than overlap_reach, as the arrays
    m and n of the pairs of sites of the unit cell that overlap, the cells R,
    and the sparse (pairs,cells) matrix of the overlap of the site m
    with the site n of the cell R"""
    from ..specialhopping import cells_within
    A = _lattice(g)
    r = np.array(g.r,dtype=float)
    rcut = overlap_reach*ratomic
    cells = np.array(cells_within(g,rcut))[:,:len(A)]
    centers = (r[None,:,:] + (cells@A)[:,None,:]).reshape(-1,3)
    near = cKDTree(r).sparse_distance_matrix(cKDTree(centers),rcut,
            output_type="ndarray")
    if np.sum(near["v"]<1e-4)>len(r): # more than each site with itself
        raise ValueError("the atomic projection of the LDOS needs one orbital "
                "at each position, and this geometry has two sites at the "
                "same position; use projection='TB'")
    pairs,row = np.unique(near["i"]*len(r)+near["j"]%len(r),
            return_inverse=True)
    table = csr_matrix((orbital_overlap(g,near["v"],ratomic),
            (row,near["j"]//len(r))),shape=(len(pairs),len(cells)))
    return pairs//len(r),pairs%len(r),cells,table


def level_overlaps(g,ratomic,channels,ks,levels):
    """For each level, a list of indices of states at one k-point, the matrix
    int Psi_a(r) Psi_b^*(r) dr over one unit cell, summed over the channels.

    The product of two Bloch sums integrated over one cell is the sum over the
    cells of the overlaps in the whole space, so the matrix is v S v^dagger,
    with v the amplitudes and
    S_nm = sum_R exp(i k.R) int phi(r-r_n-R) phi(r-r_m) dr"""
    m,n,cells,table = _overlap_table(g,ratomic)
    blocks = kpoint_blocks(ks)
    first = np.array([l[0] for l in levels])
    out = [None for l in levels]
    for p in _pieces(len(blocks),max(len(cells),len(m))): # some k-points
        phases = _cell_phases([ks[b.start] for b in blocks[p]],cells).T
        overlaps = table@phases.real + 1j*(table@phases.imag)
        for (b,s) in zip(blocks[p],overlaps.T):
            St = csr_matrix((s,(m,n)),shape=(len(g.r),len(g.r)))
            vS = [(St@v[b].T).T for v in channels] # v S
            for i in np.where((first>=b.start)&(first<b.stop))[0]: # its levels
                j = np.array(levels[i])
                out[i] = sum(w[j-b.start]@np.conjugate(v[j].T)
                             for (v,w) in zip(channels,vS))
    return out


def _square_root(m,power):
    """The power 1/2 or -1/2 of a positive definite matrix"""
    w,U = np.linalg.eigh(m)
    return (U*w**power)@np.conjugate(U.T)


def normalize_levels(g,ratomic,channels,evals,ks,scale=1.):
    """The matrices that normalize the states in real space, as a list of
    (indices of the states of a level,C): the states sum_b C_ab Psi_b have a
    density whose integral over one unit cell, with the measure of
    orbital_overlap, is the weight |Psi|^2 of the level on the sites, summed
    over the channels.

    The orbitals of neighboring sites overlap, so |Psi(r)|^2 carries the
    interference between them, and a bonding state integrates to much more
    than an antibonding one. For a single state C is the square root of
    weight/integral, so its shape does not change. The states of a
    degenerate level are not orthogonal in real space, and they are
    orthonormalized there: with P the overlaps of level_overlaps and W the
    ones on the sites, C = W^(1/2) P^(-1/2). The density of the level is then
    the same in any basis of it, and two k-points of a cell that a supercell
    folds to one energy stay as they are in the cell.

    Two energies closer than operatortk.degenerate.level_tolerance, with
    scale the energy scale of the Hamiltonian, are one
    level. A level split by more than that is normalized state by state,
    also when the splitting is far below the broadening of the map"""
    from ..operatortk import degenerate
    tol = degenerate.level_tolerance(evals,scale)
    levels = [b.start+np.array(l) for b in kpoint_blocks(ks)
              for l in degenerate.split(evals[b],tol)]
    out = []
    for (l,P) in zip(levels,level_overlaps(g,ratomic,channels,ks,levels)):
        W = sum(v[l]@np.conjugate(v[l].T) for v in channels)
        # the combinations with no weight in the channels, such as the holes
        # in a density of electrons, have no density
        w,U = np.linalg.eigh(W)
        U = U[:,w>1e-10]
        Ud = np.conjugate(U.T)
        C = U@_square_root(Ud@W@U,0.5)@_square_root(Ud@P@U,-0.5)@Ud
        out.append((l,C))
    return out
