import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import embedding
from pyqula.increase_hilbert import full2profile

# Embedding.get_gf declared an `operator` argument and never referenced it,
# so eb.get_gf(operator="sz") returned the plain Green's function while
# eb.get_ldos(operator="sz") -- the sibling method of the same class, built
# on top of that very Green's function -- did honour it. The first invariant
# used here is that relation between the two: whatever get_gf returns for a
# given operator has to reproduce get_ldos for the same one.
#
# Both used to weight the Green's function on one side, -Im diag(A G)/pi.
# Summed over the orbitals of a site that is the local matrix element only
# for an operator local to each site (a spin component): for a bond
# operator, a hopping or a random Hermitian matrix, it moved weight between
# the two ends of a bond, by 3e-2 on a honeycomb site, while h.get_ldos in
# every mode returns -Im diag(G A + A G)/(2 pi). The second invariant is
# therefore the pristine embedding against h.get_ldos(mode="green") of the
# same crystal, which is the same k-sum when the embedding uses
# gf_mode="full".


def _bond(h, seed=3):
    """A random Hermitian matrix of the cell, which couples the sites"""
    n = h.intra.shape[0]
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    return (a + a.conj().T)/2.


E, DELTA, NK = 0.4, 0.1, 12


def _pristine():
    """A crystal whose states are not eigenstates of any spin component,
    embedded without a defect"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    eb = embedding.Embedding(h)
    eb.gf_mode = "full" # the k-sum of h.get_ldos(mode="green", nk=)
    return h, eb


@pytest.mark.parametrize("which", ["bond"])
def test_the_embedding_ldos_is_the_local_matrix_element(which):
    h, eb = _pristine()
    op = _bond(h)
    got = eb.get_ldos(energy=E, delta=DELTA, nk=NK, operator=op,
                      write=False)[2]
    ref = h.get_ldos(e=E, delta=DELTA, nk=NK, mode="green", operator=op,
                     nrep=1, write=False)[2]
    assert np.max(np.abs(np.array(ref))) > 1e-2 # not a vacuous map
    assert np.max(np.abs(np.array(got)-np.array(ref))) < 1e-10
    # the map sums over the sites to the operator-resolved DOS
    g = algebra.todense(eb.get_gf(energy=E, delta=DELTA, nk=NK))
    A = algebra.todense(h.get_operator(op).get_matrix())
    assert abs(np.sum(got) + np.trace(g@A).imag/np.pi) < 1e-10
    # the one-sided weight agrees for a spin component and not for a bond,
    # so the bond is the case that pins the convention
    left = full2profile(h, -np.diag(A@g).imag/np.pi, check=False)
    assert np.max(np.abs(left-np.array(ref))) > 1e-3


def test_an_operator_without_a_matrix_is_refused():
    h, eb = _pristine()
    with pytest.raises(NotImplementedError):
        eb.get_ldos(energy=E, delta=DELTA, nk=NK, operator="valley",
                    write=False)
    with pytest.raises(ValueError):
        eb.get_ldos(energy=E, delta=DELTA, nk=NK, nsuper=2,
                    operator=algebra.todense(h.intra), write=False)


@pytest.mark.parametrize("g", [geometry.honeycomb_lattice(),
                               geometry.lieb_lattice(), geometry.chain()])
def test_the_map_around_a_defect_does_not_depend_on_the_window(g):
    """The windows of 1, 2 and 3 cells show the same defect in the same
    crystal, so the LDOS of a site that two of them have is the same, and
    the site with the strong onsite energy, the darkest one, is where the
    geometry has it"""
    h = g.get_hamiltonian(has_spin=False)
    i = len(g.r) - 1
    hv = h.copy()
    hv.add_onsite([50.*(j == i) for j in range(len(g.r))])
    eb = embedding.Embedding(h, m=hv)
    seen = {}
    for nsuper in (1, 2, 3):
        r, d = eb.get_ldos(energy=0.3, delta=0.2, nsuper=nsuper,
                           return_rd=True, write=False)
        assert np.linalg.norm(r[np.argmin(d)] - g.r[i]) < 1e-6
        sites = {tuple(np.round(ri, 4) + 0.): di for ri, di in zip(r, d)}
        common = [s for s in sites if s in seen]
        assert len(common) == (0 if nsuper == 1 else (nsuper-1)
                               **g.dimensionality*len(g.r))
        for s in common:
            assert abs(sites[s] - seen[s]) < 1e-3
        seen = sites
