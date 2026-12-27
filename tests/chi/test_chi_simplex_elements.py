"""The matrix elements of the triangle susceptibility on multi-band models.

chi_ij(q,w) = int dk sum_nm M^ij_nm(k) W_nm(k,w), with
M^ij_nm(k) = <n,k|A_i|m,k+q><m,k+q|B_j|n,k> and W_nm(k,w) the simplex
weight of the pair (n at k, m at k+q). On a one-band model M is one at
every k, so the orientation of the two factors, the conjugation of the
eigenvectors and the (i,j) layout of mode="matrix" are invisible there.
Here they are checked on models with several bands and complex
eigenvectors, against two routes that do not share the matrix elements of
chi_triangle: the same weights (simplexchi.pair_weights) contracted with
M written out from its definition, which agrees to rounding, and the
converged grid of chiAB_q at a temperature where the grid converges.
"""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import operators
from pyqula.chitk import chiAB
from pyqula.chitk import simplexchi
from pyqula.dostk.bandsectors import BandSectors
from pyqula.dostk.bandtouching import StarAverage
from pyqula.dostk.simplexdos import simplices, uniform_mesh


def _spinful_honeycomb():
    """no degeneracies left: the exchange field along a generic direction
    and the Rashba coupling split the spin, the imbalance the sublattices"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_onsite(-0.6)
    h.add_sublattice_imbalance(0.2)
    h.add_rashba(0.3)
    h.add_exchange([0.1,0.2,0.4])
    return h


def _operators(h):
    """site projectors times local spin operators, one of them not
    Hermitian, and a dense operator with every row nonzero, so that the
    operators have different numbers of nonzero rows. A and B differ, so
    that exchanging them, or i and j, changes the response"""
    def local(name): return algebra.todense(h.get_operator(name).get_matrix())
    sx,sy,sz = local("sx"),local("sy"),local("sz")
    p = [algebra.todense(operators.index(h,n=[i]).get_matrix())
         for i in range(len(h.geometry.r))]
    n = h.intra.shape[0]
    rng = np.random.default_rng(7)
    r1 = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    r2 = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    pAs = np.array([p[0]@sx,p[1]@(sx+1j*sy),r1],dtype=np.complex128)
    pBs = np.array([p[0]@sy,p[1]@sz,r2],dtype=np.complex128)
    return pAs,pBs


def _definition(h,q,nk,pAs,pBs,energies,delta,T):
    """chi_ij from the definition of M, with the weights of pair_weights. The
    average over the star of a near touching of two bands is in the weights
    here, and in the matrix elements in the kernel "sources" """
    ks = uniform_mesh(2,nk)
    hk = h.get_hk_gen()
    def eigh(kk):
        return np.linalg.eigh(np.array([algebra.todense(hk(k)) for k in kk]))
    E1,U1 = eigh(ks)
    E2,U2 = eigh(ks+np.array(q)[None,:])
    bands = BandSectors(h) # one sector, so the corners are the points
    star = StarAverage(bands.corners(nk),bands.label,E1,E2,1e-8)
    W = simplexchi.pair_weights(simplices(2,nk),E1,E2,np.array(energies),delta,T,
            star=star)
    MA = np.einsum("kan,iab,kbm->kinm",U1.conj(),pAs,U2) # <n,k|A_i|m,k+q>
    MB = np.einsum("kbm,jbc,kcn->kjmn",U2.conj(),pBs,U1) # <m,k+q|B_j|n,k>
    return np.einsum("knmw,kinm,kjmn->wij",W,MA,MB)


@pytest.mark.parametrize("kernel",["sources","simplices"])
@pytest.mark.parametrize("q",[[0.137,0.211,0.]])
def test_matrix_elements_are_those_of_the_definition(kernel,q):
    """mode="matrix", "diagonal" and "trace" against the weights contracted
    with M from its definition, at a generic q, with the eigenvectors kept"""
    h = _spinful_honeycomb()
    pAs,pBs = _operators(h)
    nk = 8
    kw = dict(energies=[0.,0.7],delta=2e-2,T=0.)
    ref = _definition(h,q,nk,pAs,pBs,**kw)
    assert np.min(np.abs(ref)) > 1e-3*np.max(np.abs(ref)) # every entry seen
    def run(mode):
        return simplexchi.chi_triangle(h,q=q,nk=nk,pAs=pAs,pBs=pBs,
                mode=mode,kernel=kernel,**kw)[1]
    scale = np.max(np.abs(ref))
    out = run("matrix")
    assert out.shape==ref.shape
    assert np.max(np.abs(out-ref)) < 1e-9*scale
    diag = np.array([np.diag(r) for r in ref])
    assert np.max(np.abs(run("diagonal")-diag)) < 1e-9*scale
    assert np.max(np.abs(run("trace")-np.mean(diag,axis=1))) < 1e-9*scale


def test_off_diagonal_entries_match_the_converged_grid():
    """the honeycomb metal at T = 0.1 t, where the grid of chiAB_q converges
    exponentially (to 3e-6 of the largest entry at nk = 48): the triangle
    has to reach it entry by entry in mode="matrix", the off-diagonal
    entries to a fraction of their own size. Their exchange, chi_ij against
    chi_ji, moves them by more than that at the finite frequency"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(-0.6)
    h.add_sublattice_imbalance(0.2)
    kw = dict(q=[0.37,0.21,0.],energies=[0.,1.],delta=0.3,T=0.1,
              mode="matrix")
    grid = np.array(chiAB.chiAB_q(h,nk=48,**kw)[1])
    tri = np.array(chiAB.chiAB_q(h,nk=32,integration="triangle",**kw)[1])
    scale = np.max(np.abs(grid))
    assert np.max(np.abs(tri-grid)) < 4e-3*scale
    for i,j in ((0,1),(1,0)):
        off = grid[:,i,j]
        assert np.min(np.abs(off)) > 3e-2*scale
        assert np.max(np.abs(tri[:,i,j]-off)/np.abs(off)) < 0.1
    assert np.abs(grid[1,0,1]-grid[1,1,0]) > 0.5*np.abs(grid[1,0,1])
