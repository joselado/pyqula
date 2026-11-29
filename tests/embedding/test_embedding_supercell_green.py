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


@pytest.mark.parametrize("energy", [0.0, 0.5, 1.3, 2.5])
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


def test_a_ribbon_supercell_matches_the_supercell_decimation():
    """In 1d the supercell can be decimated as a whole, at a cost of
    (cells)^3 per step: the two routes give the same matrix, also at a
    complex energy below the real axis, as in the density-matrix contour"""
    h = _complex(geometry.square_ribbon(3).get_hamiltonian())
    for (e, delta) in [(0.4, 1e-3), (1.1, 5e-2), (0.4-0.3j, 0.1)]:
        g = green.supercell_selfenergy(h, e=e, delta=delta,
                                       nsuper=np.int64(3))[0]
        hs = h.get_supercell(3)
        ref = bloch_selfenergy(hs, energy=e, delta=delta)[0]
        assert np.max(np.abs(ref)) > 1e-1
        assert np.max(np.abs(g-ref)) < 1e-6*np.max(np.abs(ref))


@pytest.mark.parametrize("lattice", ["square_lattice", "honeycomb_lattice",
                                     "triangular_lattice"])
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


@pytest.mark.parametrize("lattice", ["chain", "square_lattice",
                                     "honeycomb_lattice"])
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


def test_a_chain_with_second_neighbor_hopping_takes_the_supercell():
    """With a hopping beyond the next cell the chain of two-cell
    supercells is decimated; at a large delta it agrees with the converged
    k-sum"""
    h = geometry.chain().get_hamiltonian(tij=[1.0, 0.3], has_spin=False)
    g = green.supercell_selfenergy(h, e=0.4, delta=0.3, nsuper=3)[0]
    ref = np.array(dyson(h.get_dense(), [3, 1], 400, 0.4+0.3j))
    assert np.max(np.abs(g-ref)) < 1e-6*np.max(np.abs(ref))


def _longer_hoppings():
    """Hamiltonians with hoppings beyond the next cell, and supercells
    whose size is not a multiple of the range of the hoppings"""
    chain = geometry.chain()
    square = geometry.square_lattice()
    # the supercell along y makes the third neighbours along y first-cell
    # ones, so only the range along x is longer
    rectangle = geometry.square_lattice().get_supercell([1, 2])
    honeycomb = geometry.honeycomb_lattice()
    return [(chain.get_hamiltonian(tij=[1.0, 0.3]), 5), # range 2
            (chain.get_hamiltonian(tij=[1.0, 0.3, 0.2]), 4), # range 3
            (square.get_hamiltonian(tij=[1.0, 0.0, 0.2]), [3, 4]),
            (square.get_hamiltonian(tij=[1.0, 0.0, 0.2]), [4, 3]),
            (rectangle.get_hamiltonian(tij=[1.0, 0.0, 0.2]), [3, 2]),
            (honeycomb.get_hamiltonian(tij=[1.0, 0.1, 0.1, 0.05]), [3, 2])]


@pytest.mark.parametrize("case", range(6))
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
    if case == 4: assert chain_range(h) == 1 # longer only along x
    else: assert chain_range(h) > 1
    nx = nsuper if h.dimensionality == 1 else nsuper[0]
    for (e, delta) in [(0.4, 1e-2), (0.4-0.3j, 0.1)]:
        g = supercell_green(h, nsuper, energy=e, delta=delta, nk=10*nx,
                            error=1e-10)
        ref = bloch_selfenergy(h.get_supercell(nsuper), energy=e,
                               delta=delta, nk=10, mode="renormalization",
                               error=1e-10)[0]
        assert np.max(np.abs(ref)) > 1e-1
        assert np.max(np.abs(g-ref)) < 1e-10*np.max(np.abs(ref))


def test_longer_hoppings_match_the_supercell_in_the_adaptive_mode():
    """The adaptive integration over k of the two routes agrees to its
    tolerance"""
    from pyqula.greentk.supercell import supercell_green
    (h, nsuper) = _longer_hoppings()[5] # the honeycomb
    h = _complex(h)
    g = supercell_green(h, nsuper, energy=0.4, delta=0.1, mode="adaptive",
                        error=1e-6)
    ref = bloch_selfenergy(h.get_supercell(nsuper), energy=0.4, delta=0.1,
                           mode="adaptive", error=1e-6)[0]
    assert np.max(np.abs(g-ref)) < 1e-4*np.max(np.abs(ref))


@pytest.mark.parametrize("case", [0, 1, 2, 5])
def test_with_longer_hoppings_the_defect_does_not_depend_on_nsuper(case):
    """The Green's function of a defective cell is the same for every
    nsuper, also at a small delta in 2d, where the k-mesh is far from
    converged: nsuper=1 and the supercell take the same mesh"""
    (h, _) = _longer_hoppings()[case]
    h = _complex(h)
    d = h.intra.shape[0]
    mv = np.array(h.get_dense().intra) # a potential on the first site
    mv[0, 0] += 1.
    mv[1, 1] += 1.
    eb = embedding.Embedding(h, m=mv)
    eb.gf_mode = "renormalization" # the mesh of nk=30, not the adaptive default
    g1 = eb.get_gf(energy=0.4, delta=1e-3, nsuper=1, nk=30)
    for nsuper in [2, 3]:
        g = eb.get_gf(energy=0.4, delta=1e-3, nsuper=nsuper, nk=30)
        n = nsuper**h.dimensionality # cells in the supercell
        ic = n//2 # the defective cell, see embedding.onsite_supercell
        if h.dimensionality == 2 and nsuper % 2 == 0: ic -= nsuper//2
        assert np.max(np.abs(_block(g, ic, d)-g1)) < 1e-5


def test_embedding_ldos_refuses_the_old_energy_keyword():
    """e= was renamed energy= and get_ldos takes **kwargs, which swallowed
    e= and computed the map at energy 0 without a word"""
    import pytest
    from pyqula import geometry, embedding
    h = geometry.chain().get_hamiltonian(has_spin=False)
    eb = embedding.Embedding(h, m=h.copy())
    for f in (eb.ldos, eb.get_ldos, eb.dos, eb.get_dos):
        with pytest.raises(TypeError, match="energy"):
            f(e=0.3, write=False)
    d0 = eb.dos(energy=0.0, write=False, delta=1e-2)
    d1 = eb.dos(energy=1.5, write=False, delta=1e-2)
    assert abs(d0 - d1) > 1e-3 # the energy reaches the map
