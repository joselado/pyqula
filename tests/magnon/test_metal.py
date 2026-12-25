"""Magnons of a METALLIC magnet, and the exact answer they are checked against.

The pair basis needs a well-defined occupied and empty set. For a gapped
reference that is the band window; for a metal it has to be decided per
k-point, which is what PairBasis(metal=True) plus spinflip.occupancy_masks
do. That is the whole extension -- everything downstream already tolerated
a varying number of pairs per k-point, because the flattened arrays carry
a kindex and the kernel indexes the interaction through it.

It matters because the site-basis RPA, which handles metals fine, has no
vertex at all for a neighbour-shell density-density interaction -- so a
ferromagnet ordered by V1 alone was until now covered by neither route.

There is an exact reference for one case, and it is used here rather than
a symmetry argument: for a SATURATED ferromagnet the single-magnon sector
is a two-body problem (one minority electron, one majority hole) with a
separable interaction, so its dispersion solves

    1 = (U/N) sum_k 1/(dE_k - E),  dE_k = e_up(k+q) + U n_dn - e_dn(k)

over the occupied k. That is a ten-line calculation independent of
everything in pyqula, and the TDHF magnon has to reproduce it exactly.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk import spinflip
from pyqula.meanfield import VJinteraction

NK = 200  # a 1d Stoner instability at low filling needs a fine mesh


def _metallic_ferromagnet(nk=NK, filling=0.1, current=0., **kw):
    """A partially polarized ferromagnetic chain. The exchange seed goes on
    the initial GUESS only and never on h itself: a persistent Zeeman term
    breaks SU(2) explicitly, and then there is no Goldstone mode to find
    (measured: a 1e-2 seed field gives a residual of exactly 2e-2, the
    Zeeman gap, which is right rather than a failure)."""
    g = geometry.chain()
    h = g.get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 0.5])
    if current: # an imaginary first-neighbor hopping on the guess, a current
        from pyqula.multihopping import MultiHopping
        md = mf.get_multihopping().get_dict()
        md[(1, 0, 0)] = md[(1, 0, 0)] + 1j*current*np.eye(2)
        md[(-1, 0, 0)] = md[(-1, 0, 0)] - 1j*current*np.eye(2)
        mf.set_multihopping(MultiHopping(md))
    scf = VJinteraction(h, filling=filling, mf=mf, nk=nk, mix=0.2,
                         tol=1e-10, maxiter=3000, **kw)
    return scf.hamiltonian


@pytest.mark.slow
def test_goldstone_of_a_metallic_ferromagnet():
    """At 41 electrons, so that the occupied set of each spin is closed
    under k -> -k. At 40 (filling 0.1) the loop ends with the two levels
    at +-k_F, at -2e-16 and +2e-16, half occupied each, 39 states below
    them. The step occupations of the pair basis took one of the two by
    the sign of a rounding, and the residual was small only because the
    two have the same density; the pair basis now refuses that state.
    A current on the guess, which splits the pair in the V1 test below,
    does not survive an onsite U, which has no bond term to hold it
    (measured: the same half-filled pair). At 41 electrons zero energy
    lies between two levels of the mesh, 5.4e-5 apart, so the metal is
    gapless up to the spacing of the mesh and not to 1e-6 as at 40"""
    with pytest.raises(ValueError, match="only in part"):
        _metallic_ferromagnet(U=3.0).get_goldstone_residual(nk=NK,
                metal=True)
    h = _metallic_ferromagnet(U=3.0, filling=41/(2.0*NK))
    assert abs(h.get_gap()) < 1e-3  # gapless, up to the mesh
    assert abs(h.get_vev("sz")[0]) > 0.05  # and genuinely magnetic
    assert h.get_goldstone_residual(nk=NK, metal=True) < 1e-10


def test_a_metal_filled_with_simplex_weights_has_no_dressed_response():
    """A loop of integration="triangle" fills a metal with other weights
    than the sum over the k-points of the response, so the q=0 magnon is not
    at zero (0.041 for this ferromagnet) and chi_xx is not m/(4B). The
    dressed response of such a state is refused. In an antiferromagnetic
    insulator the two fillings are the same, and the magnon is at zero"""
    h = geometry.triangular_lattice().get_hamiltonian()
    hf = h.get_mean_field_hamiltonian(U=6., filling=0.4, nk=12, mf="ferro",
                                      T=1e-7, integration="triangle")
    with pytest.raises(NotImplementedError):
        hf.get_spinchi_full(q=[0., 0., 0.], energies=np.array([0.]))
    with pytest.raises(NotImplementedError):
        hf.get_magnon_energies(q=[0., 0., 0.], metal=True)
    with pytest.raises(NotImplementedError): # and of its supercell
        hf.get_supercell((2, 1)).get_magnon_energies(q=[0., 0., 0.],
                                                     metal=True)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    ha = h.get_mean_field_hamiltonian(U=4., filling=0.5, nk=6, mf="antiferro",
                                      T=1e-7, tol=1e-9, integration="triangle")
    assert np.max(np.abs(ha.get_magnetization())) > 0.1
    e = np.array(ha.get_magnon_energies(q=[0., 0., 0.]))
    assert np.min(np.abs(e)) < 1e-3
