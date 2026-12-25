import numpy as np
import pytest

from pyqula import geometry
from pyqula import classicalspin


def test_add_tensor_matches_add_heisenberg():
    """add_tensor with a Heisenberg-generating function must reproduce
    the same energy as add_heisenberg's Hamiltonian-based pair
    construction -- two independent code paths for the same model"""
    g = geometry.chain()
    g = g.get_supercell(4)
    g.dimensionality = 0

    sm1 = classicalspin.SpinModel(g)
    sm1.add_heisenberg(Jij=[1.0], Jm=[1., 1., 1.])

    sm2 = classicalspin.SpinModel(g)
    fun = classicalspin.generating_functions(name="Heisenberg", J=1.0)
    sm2.add_tensor(fun)

    np.random.seed(2)
    theta = np.random.random(len(g.r)) * np.pi
    phi = np.random.random(len(g.r)) * np.pi * 2
    sm1.theta, sm1.phi = theta.copy(), phi.copy()
    sm2.theta, sm2.phi = theta.copy(), phi.copy()
    assert np.isclose(sm1.energy(), sm2.energy())


def test_local_energies_add_up_with_pairs_of_a_site_with_its_images():
    """On the periodic 2x2 cell of the triangular lattice the third shell,
    at distance 2, is a lattice vector of the cell, so every site is coupled
    to its own six images, a pair (i,i) with J_ii=6*0.2=1.2. The local
    energy halved that pair too, as if it were a bond between two sites,
    and the local energies added up to 2.4 less than the energy"""
    np.random.seed(3)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1., 0.5, 0.2])
    diag = (sm.pairs[:, 0] == sm.pairs[:, 1]) & (np.abs(sm.j[:, 0, 0]) > 1e-8)
    assert np.any(diag) # the pairs of a site with its own images are there
    sm.add_field([0.1, -0.2, 0.3])
    sm.theta = np.random.random(sm.nspin)*np.pi # a generic state
    sm.phi = np.random.random(sm.nspin)*2.*np.pi
    local = sm.get_local_energy()
    assert np.isclose(np.sum(local), sm.energy(), atol=1e-4)


def _local_energy_from_the_total_energy(sm, ii):
    """The local energy of site ii through the total energy of a copy that
    keeps only the field on ii and the pairs touching ii, half of a bond
    and the whole of a pair of ii with its own images"""
    s = sm.copy()
    pairs, js = [], []
    for (p, j) in zip(sm.pairs, sm.j):
        if ii in p:
            pairs.append(p)
            js.append(j if p[0] == p[1] else j/2.)
    s.pairs = np.array(pairs).reshape((-1, 2))
    s.j = np.array(js).reshape((-1, 3, 3))
    s.b = sm.b*0.
    s.b[ii] = sm.b[ii]
    return s.get_energy()


def test_local_energy_is_the_energy_of_the_pairs_of_each_site():
    """The vectorized local energy against the total energy of the pairs of
    each site, on a cell with pairs of a site with its own images, an
    anisotropic exchange and a field, in a generic state"""
    np.random.seed(5)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1., 0.5, 0.2], Jm=[1., 0.7, 1.3])
    sm.add_field([0.1, -0.2, 0.3])
    sm.theta = np.random.random(sm.nspin)*np.pi
    sm.phi = np.random.random(sm.nspin)*2.*np.pi
    local = sm.get_local_energy()
    ref = [_local_energy_from_the_total_energy(sm, i) for i in range(sm.nspin)]
    assert np.max(np.abs(local-np.array(ref))) < 1e-5


def test_a_cutoff_beyond_the_range_of_the_coupling_keeps_every_pair():
    """A coupling that vanishes beyond its range gives the same pairs and
    tensors, in the same order, whether add_tensor_2d calls it on every
    pair or only on the pairs within a cutoff larger than that range. The
    tensor has a part odd in the bond and is rotated by a spiral, so a
    pair with its ends swapped or from the wrong image would show up"""
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites

    def fun(r1, r2): # first and second neighbors, with a bond-odd part
        dr = r2 - r1
        d = np.sqrt(dr.dot(dr))
        if d < 0.1 or d > 1.8: return np.zeros((3, 3))
        dz = dr@[0.2, -0.1, 0.] # D along z, which the spiral keeps
        return np.array([[1./d, dz, 0.], [-dz, 1./d, 0.], [0., 0., 0.3]])

    sm1 = classicalspin.SpinModel(g)
    sm1.add_tensor_2d(fun, ncells=2, vspiral=[0.1, 0.3])
    sm2 = classicalspin.SpinModel(g)
    sm2.add_tensor_2d(fun, ncells=2, vspiral=[0.1, 0.3], cutoff=2.)
    assert len(sm1.pairs) > 1 + 4*6 # the second shell is there
    assert np.array_equal(sm1.pairs, sm2.pairs)
    assert np.array_equal(sm1.j, sm2.j)


def test_the_energy_is_linear_in_the_unit_of_a_long_range_coupling():
    """A 1/r^3 coupling in eV is below 1e-5 already at a few sites, and
    the energy of a generic state is still the sum over every pair, in the
    cell and with its periodic images turned by a spiral, counterclockwise
    for a positive angle"""
    g = geometry.triangular_lattice().get_supercell(4) # 16 sites
    unit = 1e-4

    def fun(r1, r2): # anisotropic, with a part odd in the bond, D along z
        dr = r2 - r1
        d = np.sqrt(dr.dot(dr))
        dz = dr@[0.2, -0.1, 0.]
        return unit*np.array([[1., dz, 0.], [-dz, 1., 0.], [0., 0., -2.]])/d**3

    np.random.seed(7)
    theta = np.random.random(len(g.r))*np.pi
    phi = np.random.random(len(g.r))*2.*np.pi
    m = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi),
                  np.cos(theta)]).T
    for (nc, q) in [(0, [0., 0.]), (1, [0.1, 0.3])]:
        sm = classicalspin.SpinModel(g)
        if nc == 0: sm.add_tensor(fun)
        else: sm.add_tensor_2d(fun, ncells=nc, vspiral=q)
        sm.theta, sm.phi = theta, phi
        ref = 0.
        for a in range(-nc, nc+1):
            for b in range(-nc, nc+1):
                angle = np.pi*(q[0]*a + q[1]*b)
                (c, s) = np.cos(angle), np.sin(angle)
                R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                for i in range(len(m)):
                    for j in range(len(m)):
                        if a == b == 0 and i == j: continue
                        t = fun(g.r[i], g.r[j] + a*g.a1 + b*g.a2)
                        ref += m[i]@t@R@m[j]
        assert abs(sm.energy() - ref) < 1e-9*abs(ref)


def test_the_minimum_does_not_depend_on_the_direction_of_the_field():
    """The square antiferromagnet in a field h cants to E/N=-4-h^2/32 with a
    magnetization -h/16 along the field, whatever the direction of the
    field, and the model is not frustrated, so every random start gets
    there. In the angles the poles are stationary points, where a
    minimization can stop in the collinear state of energy -4 and no
    magnetization when the field is along z"""
    g = geometry.square_lattice().get_supercell(4) # 16 sites
    h = 0.5
    for v in [np.array([1., 0., 0.]), np.array([0., 0., 1.])]:
        sm = classicalspin.SpinModel(g)
        sm.add_heisenberg(Jij=[1.0])
        sm.add_field(h*v)
        for seed in range(6):
            np.random.seed(seed)
            sm.minimize_energy(tries=1, verbose=False)
            assert abs(sm.energy()/16 + 4. + h**2/32) < 1e-4
            m = np.mean(sm.magnetization, axis=0)
            assert np.max(np.abs(m + h/16*v)) < 1e-3


def test_every_minimization_ends_without_torque_on_the_spins():
    """In a minimum every spin is parallel to its local field, so the torque
    m_i x dE/dm_i vanishes. The open ferromagnetic chain with a DM coupling
    winds softly against a small field, so a minimization that stops early
    leaves a torque there. The model has one minimum, so every random start
    ends with the same energy too"""
    g = geometry.chain().get_supercell(12)
    g.dimensionality = 0

    def fun(r1, r2): # exchange -0.5 and DM vector 0.4 along z
        dx = r2[0] - r1[0]
        if abs(abs(dx) - 1.) > 1e-3: return np.zeros((3, 3))
        dm = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 0.]])
        return -0.5*np.identity(3) + 0.4*np.sign(dx)*dm

    sm = classicalspin.SpinModel(g)
    sm.add_tensor(fun)
    sm.add_field([0., 0.05, 0.])
    es = []
    for seed in range(20):
        np.random.seed(seed)
        sm.minimize_energy(tries=1, verbose=False)
        m = sm.magnetization
        f = sm.b.copy() # dE/dm_i
        for ((i, j), t) in zip(sm.pairs, sm.j):
            f[i] += t@m[j]
            f[j] += t.T@m[i]
        assert np.max(np.abs(np.cross(m, f))) < 1e-4
        es.append(sm.energy())
    assert np.max(es) - np.min(es) < 1e-6


def test_an_added_energy_is_part_of_the_energy_that_is_minimized():
    """One spin with E(mz)=mz/2-mz-3*mz^2, the last two terms given as calle.
    The minimum is -3.5 at mz=1, where the field alone is at its maximum, and
    the other local minimum is -2.5 at mz=-1"""
    g = geometry.square_lattice()
    g.dimensionality = 0

    def calle(sm):
        mz = sm.get_magnetization()[2][0]
        return -mz - 3.*mz**2

    np.random.seed(0)
    sm = classicalspin.SpinModel(g)
    sm.add_field([0., 0., 0.5])
    sm.minimize_energy(calle=calle, verbose=False)
    assert abs(sm.energy() + calle(sm) + 3.5) < 1e-4


def test_a_site_is_coupled_with_its_images_and_not_with_itself():
    """A coupling that is finite at zero distance, exp(-d^2) Sz Sz, gives no
    anisotropy to a single spin, and in the square lattice the energy per
    site is the sum over the eight sites around"""
    fun = classicalspin.generating_functions(name="ZZ",
            fc=lambda d: np.exp(-d**2))
    g = geometry.square_lattice()
    sm = classicalspin.SpinModel(g) # the spin along z
    sm.add_tensor(fun)
    assert sm.energy() == 0.
    sm.add_tensor_2d(fun, ncells=1)
    assert abs(sm.energy() - 4.*np.exp(-1.) - 4.*np.exp(-2.)) < 1e-5


def test_the_spiral_wavevector_has_the_chirality_of_the_texture():
    """With a Dzyaloshinskii-Moriya coupling the energy of a spiral depends
    on its sense. The primitive cell with vspiral=[v,0] has the energy per
    site of four cells with the spins at the angle +pi*v*x"""
    fd = classicalspin.generating_functions(name="DM", J=0.6,
            v=np.array([0., 1., 0.]))
    fh = classicalspin.generating_functions(name="Heisenberg", J=-1.)
    g = geometry.square_lattice()
    es = []
    for v in [0.5, -0.5]: # a period of four cells
        sm = classicalspin.SpinModel(g)
        ss = classicalspin.SpinModel(g.get_supercell((4, 1)))
        for fun in [fd, fh]:
            sm.add_tensor_2d(fun, vspiral=[v, 0.])
            ss.add_tensor_2d(fun)
        sm.theta[:], ss.theta[:] = np.pi/2, np.pi/2 # in the plane
        ss.phi = np.pi*v*ss.geometry.r[:, 0]
        es.append(sm.energy())
        assert abs(sm.energy() - ss.energy()/4.) < 1e-5
    assert abs(es[0] - es[1]) > 1. # the two senses are different states


def test_a_spiral_needs_couplings_that_keep_their_form():
    """With the DM vector in the plane, the bonds of the next cell of a spiral
    are not those of the first one, turned, and the sum over one cell is not
    the energy per cell: 0.2687 against zero in four cells. A tensor with no
    component between z and the plane is kept by half a turn per cell"""
    dm = classicalspin.generating_functions(name="DM") # D in the plane
    rkky = classicalspin.generating_functions(name="RKKYTI",
            fc=lambda d: d < 1.1)
    g = geometry.square_lattice()
    with pytest.raises(ValueError):
        classicalspin.SpinModel(g).add_tensor_2d(dm, vspiral=[0.5, 0.])
    sm = classicalspin.SpinModel(g)
    ss = classicalspin.SpinModel(g.get_supercell((2, 1)))
    sm.add_tensor_2d(rkky, vspiral=[1., 0.])
    ss.add_tensor_2d(rkky)
    sm.theta[:], sm.phi[:] = 1., 0.3
    ss.theta[:], ss.phi = 1., 0.3 + np.pi*(ss.geometry.r[:, 0]
            - ss.geometry.r[0, 0])
    assert abs(sm.energy() - ss.energy()/2.) < 1e-5


def test_a_collinear_guess_does_not_end_at_a_maximum():
    """Collinear spins along the field have no torque on them. In a field
    h=8 along z the square antiferromagnet has its minimum at the canted
    state, E/N=-4-h^2/32=-6, also from the Neel state along z. The Neel
    state of an easy axis is a minimum, and is returned as given"""
    g = geometry.square_lattice().get_supercell(2)
    d = np.sum(np.round(g.r - g.r[0]), axis=1)
    theta = np.pi*(d % 2) # Neel state along z
    phi = np.zeros(4)
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1.0])
    sm.add_field([0., 0., 8.])
    sm.minimize_energy(theta0=theta, phi0=phi, verbose=False)
    assert abs(sm.energy()/4 + 6.) < 1e-6
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1.0], Jm=[0.5, 0.5, 1.])
    sm.add_field([0., 0., 2.])
    sm.minimize_energy(theta0=theta, phi0=phi, verbose=False)
    assert np.max(np.abs(sm.magnetization[:, 2] - np.cos(theta))) < 1e-8


def test_a_field_per_site_enters_the_energy_once():
    """Free spins in a field b_i each have the energy sum_i b_i.S_i"""
    g = geometry.chain().get_supercell(4)
    rng = np.random.default_rng(0)
    b = rng.random((4, 3))
    sm = classicalspin.SpinModel(g)
    sm.add_field(b)
    sm.theta, sm.phi = np.pi*rng.random(4), 2*np.pi*rng.random(4)
    m = np.array(sm.get_magnetization()).T
    assert abs(sm.energy() - np.sum(m*b)) < 1e-10
