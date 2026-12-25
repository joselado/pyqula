import numpy as np

from pyqula import geometry
from pyqula import islands
from pyqula import potentials
from pyqula import specialhamiltonian


def test_site_operators_of_a_nambu_island_sum_to_the_total_dos():
    """The site operator of a Nambu Hamiltonian projects on the whole site,
    electrons and holes, so the site-projected DOS summed over the sites is
    the total DOS; its electron sector summed over the sites is the DOS
    projected on the electrons. It used to be an onsite energy, -1 on the
    holes, whose DOS vanished on a particle-hole symmetric spectrum"""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=6, rot=0.)
    h = g.get_hamiltonian(has_spin=True)
    h.add_swave(0.2)
    h.add_rashba(0.1)
    h.add_exchange([0., 0., 0.15])
    kw = dict(energies=np.linspace(-3., 3., 31), delta=0.1, mode="ED",
              write=False)
    total = h.get_dos(**kw)[1]
    electron = h.get_dos(operator="electron", **kw)[1]
    n = len(g.r)
    site = [h.get_dos(operator=h.get_operator("site", index=i), **kw)[1]
            for i in range(n)]
    site_e = [h.get_dos(operator=h.get_operator("site", index=i,
              sector="electron"), **kw)[1] for i in range(n)]
    assert np.allclose(np.sum(site, axis=0), total, atol=1e-8)
    assert np.allclose(np.sum(site_e, axis=0), electron, atol=1e-8)
    assert np.min(site[0]) >= -1e-10  # a density, not a difference


def test_site_profiles_weight_electrons_and_holes_alike():
    """The operator "ldos" has the normalized LDOS profile on its diagonal,
    so its expectation value on any state is an average of the profile,
    between its smallest and its largest value, for a Nambu state too. The
    operator "potential" is the one of the same Potential object"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.5)
    h.shift_fermi(1.0)
    h.add_swave(0.2)
    op = h.get_operator("ldos", e=0.6, delta=0.1)
    d = np.real(op.get_matrix().diagonal())
    w = h.get_bands(kpath=[[0.13, 0.31, 0.]], operator=op, write=False)[2]
    assert np.ptp(d) > 0.1
    assert np.min(w) > np.min(d) and np.max(w) < np.max(d)
    hs = h.get_supercell(3)
    pot = potentials.commensurate_potential(hs.geometry, amplitude=1.0)
    diff = hs.get_operator("potential").get_matrix() \
            - hs.get_operator(pot).get_matrix()
    assert abs(diff).max() < 1e-12


def test_site_operators_of_a_three_orbital_model_hold_two_electrons():
    """The three orbitals of MoS2 are three sites at the same position. The
    occupations of the three hold the two electrons per cell in total, and
    each one is the density of the occupied eigenstates on that orbital"""
    h = specialhamiltonian.three_band_tmdc()
    nk = 4
    occ = [np.sum(h.get_vev(h.get_operator("site", index=i), nk=nk))
           for i in range(3)]
    ref = np.zeros(6)
    hk = h.get_hk_gen()
    for x in range(nk):
        for y in range(nk):
            es, ws = np.linalg.eigh(np.array(hk([x/nk, y/nk, 0.])))
            ref += np.sum(np.abs(ws[:, es < 0.])**2, axis=1)/nk**2
    assert np.isclose(np.sum(occ), 2.)
    assert np.allclose(occ, ref.reshape(3, 2).sum(axis=1), atol=1e-6)
