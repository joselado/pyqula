"""The BSE refuses what it cannot do before it does any work, and does not
return a quietly different answer from the one asked for.

Each case here used to be one of two things: an error raised only after
the expensive part had run (the diagonalization of the mesh, the screened
interaction), or a result that silently differed from the request (the
number of exciton bands, the kernel of a complex interaction).
"""
import numpy as np
import pytest

from testutils import gapped_ionic_chain
from pyqula import geometry
from pyqula.multihopping import MultiHopping
from pyqula.bsetk.interaction import density_interaction, bare_interaction


def test_a_complex_density_interaction_is_refused():
    """W(-Q) is taken as conj(W(Q)) throughout the kernel, which holds for
    the real W(d) of every density-density interaction and would be
    silently wrong at finite Q for a complex one"""
    h = gapped_ionic_chain()
    W = density_interaction(h, U=1.0, V1=0.5)
    W[(1, 0, 0)] = W[(1, 0, 0)]*(1. + 0.1j)
    with pytest.raises(ValueError, match="real"):
        bare_interaction(h, V=W)


def test_every_route_takes_an_exchange_that_flips_the_spins_or_refuses_it():
    """h.V holds only the z part of J S_i.S_j. The dense solver, whose
    kernel tests/magnon/test_exchange_rung.py checks, sums the three spin
    channels, and so do the iterative solver and the Chebyshev optics. The
    screening and the quantics solver take one density-density matrix, and
    refuse, since h.V alone gives other energies"""
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    h = g.get_hamiltonian()
    h.add_exchange([[0.2, 0.3, 0.4], [-0.2, -0.3, -0.4]])  # off every axis
    h = h.get_mean_field_hamiltonian(U=2.0, J1=1.0, filling=0.5,
                                     mf="antiferro", nk=12, mix=0.3)
    es = h.get_exciton_energies(nk=12, Q=[0.2, 0., 0.], tda=True)
    es1 = h.get_exciton_energies(nk=12, Q=[0.2, 0., 0.], tda=True,
                                 solver="iterative", neig=3)
    assert np.max(np.abs(es[0:3] - es1)) < 1e-10
    s, s1 = [h.get_excitonic_optical_conductivity(energies=[2., 3.], nk=12,
             method=method)[1] for method in ("dense", "kpm")]
    assert np.max(np.abs(s - s1)) < 1e-6*np.max(np.abs(s))
    for kw in (dict(screening="rpa"), dict(solver="qtt", tda=True)):
        with pytest.raises(NotImplementedError, match="exchange"):
            h.get_exciton_energies(nk=4, **kw)
    W = density_interaction(h, U=2.0)  # given by the user, it is taken
    assert len(h.get_exciton_energies(nk=4, V=W, screening="rpa")) > 0


def test_a_pocket_at_the_shifted_points_is_refused():
    """A band that is empty at every point k of the mesh and filled at one
    point k+Q: the pair with its electron there does not exist, and it was
    the lowest one, 1.18 where the free pairs start at 1.64. The same model
    with the band pushed up is an insulator and keeps its excitons"""
    def model(e):
        h = geometry.bichain().get_hamiltonian(has_spin=False)
        m = np.array([[e, 0.2], [0.2, -1.4]], dtype=np.complex128)
        t = np.diag([1., -0.1]).astype(np.complex128)
        h.set_multihopping(MultiHopping({(0, 0, 0): m, (1, 0, 0): t,
                                         (-1, 0, 0): t}))
        return h
    kw = dict(V={(0, 0, 0): np.array([[0., 0.8], [0.8, 0.]])}, nk=9)
    assert np.linalg.eigvalsh(model(1.9).get_hk_gen()([0.5, 0., 0.]))[1] < 0.
    assert len(model(1.9).get_exciton_energies(Q=[0., 0., 0.], **kw)) == 9
    with pytest.raises(ValueError, match="k\\+Q"):
        model(1.9).get_exciton_energies(Q=[1/18, 0., 0.], **kw)
    assert len(model(2.6).get_exciton_energies(Q=[1/18, 0., 0.], **kw)) == 9


def test_an_empty_band_window_is_refused():
    """nv=0 keeps no valence band, so there is no pair, and it does not mean
    all of them"""
    h = gapped_ionic_chain()
    for kw in (dict(nv=0), dict(nc=0), dict(nc=-1)):
        with pytest.raises(ValueError, match="empty band window"):
            h.get_exciton_energies(nk=4, **kw)


def test_a_dirac_point_on_the_mesh_has_no_static_polarizability():
    """The two levels of the honeycomb lattice at K are equal up to rounding.
    Their pair has a zero energy denominator, and gave 1e14 for the static
    polarizability at q=0 on a mesh that holds K."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(ValueError, match="gap"): h.get_polarizability(nk=6)
    chi = h.get_polarizability(nk=5)[1] # between the points of this mesh
    assert np.max(np.abs(chi)) < 1.
