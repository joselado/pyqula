import numpy as np

from pyqula import geometry
from pyqula import classicalspin
from pyqula.classicalspintk.align import most_perpendicular_vector, most_perp_basis


def _small_heisenberg_model(seed=0):
    """Small 0d Heisenberg spin model, minimized, small enough to run
    in well under a second"""
    np.random.seed(seed)
    g = geometry.triangular_lattice()
    g = g.get_supercell(3) # 9 sites
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1.0], Jm=[1., 1., 1.])
    sm.minimize_energy(tries=1)
    return sm


def test_local_energy_sum_matches_total_energy():
    sm = _small_heisenberg_model()
    local = sm.get_local_energy()
    assert np.isclose(np.sum(local), sm.energy(), atol=1e-4)


def test_local_energy_handles_site_without_exchange_pairs():
    """Regression test: get_local_energy used to crash with an
    IndexError for any site with zero exchange interactions, because
    the empty-pairs list became a (0,) array instead of (0,2), which
    broke jax's indsjs[:,0] indexing"""
    g = geometry.chain()
    g = g.get_supercell(2)
    sm = classicalspin.SpinModel(g)
    sm.add_field([0., 0., 1.0]) # only a field, no exchange interactions
    local = sm.get_local_energy()
    assert np.allclose(local, 1.0) # each spin starts along +z, aligned with b


def test_regroup_merges_duplicate_and_reverse_pairs():
    pairs = np.array([[0, 1], [1, 0], [0, 1]])
    j0 = np.diag([1., 2., 3.])
    j1 = np.diag([4., 5., 6.]) # stored for the reversed (1,0) pair
    j2 = np.diag([0.5, 0.5, 0.5])
    js = np.array([j0, j1, j2])
    outp, outj = classicalspin.regroup(pairs, js)
    assert outp.shape == (1, 2)
    assert tuple(outp[0]) == (0, 1)
    expected = j0 + j1.transpose() + j2
    assert np.allclose(outj[0], expected)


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


def test_most_perpendicular_vector_is_orthogonal_to_aligned_set():
    np.random.seed(3)
    vs = np.array([[0., 0., 1.] for _ in range(5)])
    v = most_perpendicular_vector(vs)
    assert abs(v[2]) < 1e-3 # perpendicular to the common z axis


def test_most_perp_basis_puts_aligned_vectors_in_plane():
    np.random.seed(4)
    vs = np.array([[0., 0., 1.] for _ in range(5)])
    ovs = most_perp_basis(vs)
    # in the rotated frame, the component along the most-perpendicular
    # vector (3rd axis) must vanish since the inputs were all
    # perpendicular to it by construction
    assert np.allclose(ovs[:, 2], 0., atol=1e-3)


def _fresh_interpreter(code):
    """Run code in a new interpreter, so that the imports it makes come
    before anything else of jax or pyqula"""
    import subprocess, sys, os
    src = os.path.join(os.path.dirname(__file__), "..", "..", "src")
    # src goes in front of the PYTHONPATH of the session, which may hold
    # the dependencies of an install made with pip --target
    path = [os.path.abspath(src)] + [p for p in
            os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path))
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_the_minimizers_follow_the_package_gpu_switch():
    """classicalspin and symmetrytk.localsymmetry used to call
    jax.config.update('jax_platform_name','cpu') at import time, which in a
    script importing them first moved every later GPU call of the process
    onto the CPU. They now follow pyqula.gpu like everything else: the CPU
    by default, the device when the switch is set. Run in a fresh
    interpreter, since this session may already have imported them"""
    on_import = _fresh_interpreter("\n".join([
        "from pyqula import classicalspin",
        "from pyqula.symmetrytk import localsymmetry",
        "from pyqula.classicalspintk import align",
        "import jax.numpy as jnp; print(jnp.ones(2).devices())"]))
    assert "Cpu" in on_import, on_import
    switched = _fresh_interpreter("\n".join([
        "import numpy as np",
        "from pyqula import gpu, classicalspin",
        "gpu.set_gpu(gpu.is_gpu_available())",
        "e = classicalspin.energy_jax(np.ones(4), np.ones((2,3)),",
        "        np.ones((1,3,3)), np.array([[0,1]]))",
        "print(('Cuda' if gpu.is_gpu_available() else 'Cpu') in str(e.devices()))"]))
    assert switched == "True", switched


def test_energy_is_a_python_number_and_minimize_can_be_silent(capsys):
    """energy() used to hand back a zero-dimensional jax array, and
    minimize_energy printed its result with no way to turn that off"""
    np.random.seed(0)
    g = geometry.triangular_lattice().get_supercell(3)
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1.0])
    capsys.readouterr() # drop anything printed while building the model
    sm.minimize_energy(tries=1, verbose=False)
    assert capsys.readouterr().out == ""
    assert type(sm.energy()) is float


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
