import numpy as np

from pyqula import geometry, islands, ldos


def test_real_space_ldos_integrates_to_one_state():
    """The continuum-space LDOS from ldos.ldosr_generator is a density of
    states, so its integral over all energies is the total weight the
    eigenstates put on the sampled neighbourhood -- and since the sampling
    weights are normalized to one and the site densities of a complete set
    of eigenstates sum to one per site, that integral is exactly 1.

    It used to be pi, because ldostk/ldosr.py accumulated calculate_dos's
    output raw. calculate_dos returns pi times a sum of unit-normalized
    Lorentzians (see dostk/eigtodos.py), and every routine that reports a
    density of states divides by pi -- dos.dos_kmesh, dos's two
    energy-window routines, dostk/adaptivedos, ldos.multi_ldos_tb and
    ldostk/atomicmultildos all do. This one did not, so a real-space LDOS
    map was pi times a real-space LDOS map.

    The window has to cover the whole spectrum and delta has to be small
    against it, so the residual here is the Lorentzian tail outside the
    grid, not the normalization.
    """
    g = islands.get_geometry(name="honeycomb", n=3, nedges=6, rot=0.0)
    h = g.get_hamiltonian(has_spin=False)
    es = np.linspace(-8.0, 8.0, 6001)
    f = ldos.ldosr_generator(h, es=es, delta=2e-2, nn=6, rs=0.2)
    for r in [g.r[0], g.r[len(g.r)//2]]:
        (e, y) = f(r)
        assert np.all(y >= 0.)  # a density of states is non-negative
        assert abs(np.trapezoid(y, e) - 1.0) < 5e-3


def test_real_space_ldos_on_a_site_is_the_site_ldos_of_the_crystal():
    """With a single neighbor (nn=1) the continuum-space LDOS on top of a
    site is the LDOS of that site, a zone average, so in a periodic system
    it does not grow with the number of k-points. The reference is
    h.get_ldos on the same mesh, with Rashba coupling, a tilted exchange
    and an onsite energy that makes the sites inequivalent."""
    g = geometry.honeycomb_lattice().get_supercell((3, 2))
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_onsite(lambda r: 0.3*r[0])
    ref = h.get_ldos(e=0.3, delta=0.05, nk=5, nrep=1, write=False)[2]
    f = ldos.ldosr_generator(h, es=np.array([0.3]), delta=0.05, nn=1, nk=5)
    ds = np.array([f(r)[1][0] for r in g.r])
    assert np.max(np.abs(ds - ref)) < 1e-8
    assert np.ptp(ref) > 1e-2  # the sites are told apart


def test_real_space_ldos_has_the_period_of_the_crystal():
    """The continuum-space LDOS is the same at a point, at its images in
    other unit cells and in a supercell, also when the point is closer to a site
    of a neighboring cell than to the ones of its own"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_onsite([1., -1.])
    hs = h.get_supercell(5)
    kw = dict(es=np.array([-1.2, 1.2]), delta=0.05)
    f = ldos.ldosr_generator(h, nk=10, **kw)
    fs = ldos.ldosr_generator(hs, nk=2, **kw)
    (g, shift) = (h.geometry, hs.geometry.r[0]-h.geometry.r[0])
    for x in (-0.5, 0.1, 0.5, 0.9): # the sites are at -0.5 and 0.5
        r = np.array([x, 0.2, 0.])
        ds = np.array([f(r)[1], f(r+g.a1)[1], f(r-3*g.a1)[1], fs(r+shift)[1]])
        assert np.max(np.abs(ds-ds[0])) < 1e-8
    assert abs(f(g.r[0])[1][0]-f(g.r[1])[1][0]) > 0.1 # inequivalent sites
