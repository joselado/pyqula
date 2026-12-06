import numpy as np

from pyqula import islands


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
