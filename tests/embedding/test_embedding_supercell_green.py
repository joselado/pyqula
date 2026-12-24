"""The Green's function of an embedding in a supercell (nsuper>1) is the
decimation of the unit cell propagated over the supercell, on the k-mesh of
the nsuper=1 Green's function. It used to be a k-sum over the whole
Brillouin zone with the default nk=100, so at delta=1e-3 the local Green's
function of a metallic chain was about -20i instead of -0.5i
(bug_audit_9.md #78). So the local Green's function does not depend on
nsuper, and the whole supercell matrix agrees with independent routes."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import green
from pyqula import embedding
from pyqula.dyson import dyson
from pyqula.greentk.selfenergy import bloch_selfenergy


def _complex(h):
    """Rashba, a tilted exchange and a potential that breaks inversion, so
    that a transposed or swapped block shows"""
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_onsite(lambda r: 0.2*r[1] + 0.1*r[0])
    return h


def _block(g, i, d):
    return g[i*d:(i+1)*d, i*d:(i+1)*d]


@pytest.mark.parametrize("energy", [0.5])
def test_the_chain_supercell_is_the_analytic_one(energy):
    """G_nm = G_00 lambda^|n-m| on the chain with t=1, with
    G_00 = 1/sqrt(z^2-4) and lambda = (z - sqrt(z^2-4))/2, |lambda|<1"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    z = energy + 1e-3j
    root = np.sqrt(z**2 - 4.)
    if (1./root).imag > 0.: root = -root # the retarded branch
    lam = (z - root)/2.
    if abs(lam) > 1.: lam = 1./lam
    n = 5
    ref = np.array([[lam**abs(i-j)/root for j in range(n)] for i in range(n)])
    for nk in [10, 100]: # nk does not enter in 1d
        g = green.supercell_selfenergy(h, e=energy, delta=1e-3, nk=nk,
                                       nsuper=n)[0]
        assert np.max(np.abs(g-ref)) < 1e-5*np.max(np.abs(ref))


@pytest.mark.parametrize("lattice", ["honeycomb_lattice"])
def test_a_2d_supercell_matches_the_k_sum_at_a_large_delta(lattice):
    """At delta=0.3 the k-sum over the whole zone is converged with
    nk=200, and the two routes give the same matrix, for a supercell with
    different sizes along the two lattice vectors too"""
    h = _complex(getattr(geometry, lattice)().get_hamiltonian())
    for nsuper in [[2, 3], [3, 2]]:
        g = green.supercell_selfenergy(h, e=0.4, delta=0.3, nk=200,
                                       nsuper=nsuper)[0]
        ref = np.array(dyson(h.get_dense(), nsuper, 200, 0.4+0.3j))
        assert np.max(np.abs(g-ref)) < 1e-6*np.max(np.abs(ref))


@pytest.mark.parametrize("lattice", ["honeycomb_lattice"])
def test_the_local_green_function_does_not_depend_on_nsuper(lattice):
    """Every cell of a pristine supercell has the Green's function of the
    unit cell, and with a defect the defective cell has the same Green's
    function for every nsuper, since the embedding is exact. On the
    k-mesh of gf_mode="renormalization" the two take the same mesh, so they
    agree to round-off; the adaptive default of 2d agrees to its tolerance
    (test_embedding_default_mesh.py)"""
    h = _complex(getattr(geometry, lattice)().get_hamiltonian())
    d = h.intra.shape[0]
    mv = np.array(h.get_dense().intra) # a potential on the first site
    mv[0, 0] += 1.
    mv[1, 1] += 1.
    local = [] # the nsuper=1 Green's function, pristine and defective
    for m in [None, mv]:
        eb = embedding.Embedding(h, m=m)
        eb.gf_mode = "renormalization" # the same mesh, nk=100, in 2d
        g1 = eb.get_gf(energy=0.4, delta=1e-3, nsuper=1, nk=100)
        local.append(g1)
        for nsuper in [2, 3]:
            g = eb.get_gf(energy=0.4, delta=1e-3, nsuper=nsuper, nk=100)
            n = nsuper**h.dimensionality # cells in the supercell
            if m is None: cells = range(n) # every cell
            else: # the defective one, see embedding.onsite_supercell
                ic = n//2
                if h.dimensionality == 2 and nsuper % 2 == 0: ic -= nsuper//2
                cells = [ic]
            for i in cells:
                assert np.max(np.abs(_block(g, i, d)-g1)) < 1e-6
    assert np.max(np.abs(local[0]-local[1])) > 1e-2 # the defect matters


def _longer_hoppings():
    """A Hamiltonian with hoppings beyond the next cell, and a supercell
    whose size is not a multiple of the range of the hoppings: the 2d
    honeycomb lattice with longer-range hoppings"""
    honeycomb = geometry.honeycomb_lattice()
    return [(honeycomb.get_hamiltonian(tij=[1.0, 0.1, 0.1, 0.05]), [3, 2])]


@pytest.mark.parametrize("case", [0])
def test_longer_hoppings_match_the_decimation_of_the_whole_supercell(case):
    """With hoppings beyond the next cell, the chain of supercells of as
    many cells as the range of the hoppings is decimated, and not the
    whole supercell. The new route takes nk points in the zone of the unit
    cell, so on the same k-mesh, nk points in the zone of the supercell
    for the whole one, the two routes give the same matrix to round-off,
    also at a complex energy below the real axis"""
    from pyqula.htk.kchain import detect_longest_hopping
    from pyqula.greentk.supercell import supercell_green
    from pyqula.greentk.supercell import chain_range
    (h, nsuper) = _longer_hoppings()[case]
    h = _complex(h)
    assert detect_longest_hopping(h) > 1
    assert chain_range(h) > 1
    nx = nsuper if h.dimensionality == 1 else nsuper[0]
    for (e, delta) in [(0.4, 1e-2), (0.4-0.3j, 0.1)]:
        g = supercell_green(h, nsuper, energy=e, delta=delta, nk=10*nx,
                            error=1e-10)
        ref = bloch_selfenergy(h.get_supercell(nsuper), energy=e,
                               delta=delta, nk=10, mode="renormalization",
                               error=1e-10)[0]
        assert np.max(np.abs(ref)) > 1e-1
        assert np.max(np.abs(g-ref)) < 1e-10*np.max(np.abs(ref))


def test_a_non_reciprocal_chain_is_refused():
    """The propagation from cell to cell takes the forward hoppings only.
    Its local Green's function was 0.018-0.489i where the k-sum of the
    chain is 0.036-0.622i"""
    h = geometry.chain().get_hamiltonian(has_spin=False).get_multicell()
    for t in h.hopping:
        if t.dir[0]==-1: t.m = 0.6*t.m
    h.non_hermitian = True
    with pytest.raises(ValueError, match="not the dagger"):
        green.supercell_selfenergy(h, e=0.3, delta=0.5, nsuper=2)
