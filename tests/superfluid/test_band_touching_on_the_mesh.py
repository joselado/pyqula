"""The conventional/geometric split with a band touching on the k-mesh.

The kagome lattice has a Dirac point at K = (1/3,2/3), which lies on the
nk x nk mesh whenever nk is a multiple of 3. The decomposition used to
raise there ("degenerate normal-state bands with a finite interband
current"), while nk=20, 22, 31, 40, 41 all gave the same converged split:
the split is a Brillouin-zone integral of a bounded integrand, and only
the one mesh point sitting on the touching is ambiguous, because the
band basis there depends on the direction from which it is approached.
The geometric part is summed on the mesh shifted inside its step, which
has no point on the touching."""
import numpy as np

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw


def _kagome(mu=1.0, delta=0.2):
    """Kagome lattice with the chemical potential at the Dirac point
    (E=1 for the flat band at E=-2), where the touching weighs most."""
    h = geometry.kagome_lattice().get_hamiltonian()
    h.add_onsite(-mu)
    h.add_swave(delta)
    return h


def test_kagome_dirac_point_on_the_mesh():
    """nk=21 puts K on the mesh. The split must keep the C3 isotropy of
    the lattice, and both parts have to agree with a mesh that misses K. Taking the split at K in whatever basis eigh returns gives a
    conventional part of 0.0768 instead of 0.0573."""
    h = _kagome()
    out = sw.superfluid_weight_decomposition(h, nk=21, T=0.)
    c = out["conventional"]
    assert abs(c[0, 0]-c[1, 1]) < 1e-10*c[0, 0], c # C3: xx = yy
    assert abs(c[0, 1]) < 1e-10*c[0, 0], c # and no xy
    ref = sw.superfluid_weight_decomposition(h, nk=40, T=0.)
    for key in ["conventional", "geometric"]:
        (a, b) = (out[key][0, 0], ref[key][0, 0])
        assert abs(a-b) < 3e-2*b, (key, a, b)


def test_a_zero_level_on_the_mesh_keeps_the_lattice_symmetry():
    """The extended s-wave of the honeycomb lattice vanishes at K, so at
    zero onsite energy the BdG matrix is zero there and nk=6 puts that
    point on the mesh. Every state of a degenerate zero level is half
    filled at T=0, so the weight is C3 isotropic and scales with the
    Hamiltonian. The split without pairing still has to add up to the Kubo
    weight of the same points."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_pairing(delta=0.05, mode="extended_swave")
    D = sw.superfluid_weight(h, nk=6, T=0.)
    for (s, Ds) in [(1., D), (1e-3, sw.superfluid_weight(h*1e-3, nk=6, T=0.))]:
        assert np.max(np.abs(Ds/s-D[0, 0]*np.identity(2))) < 1e-10, (s, Ds)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.setup_nambu_spinor()
    D = sw.superfluid_weight(h, ks=sw._shifted_mesh(h.geometry, 2, 6), T=0.)
    out = sw.superfluid_weight_decomposition(h, nk=6, T=0.)
    assert np.max(np.abs(out["total"]-D)) < 1e-10, (out, D)


def test_line_of_crossings_of_decoupled_bands():
    """Two identical square-lattice layers coupled by lam sin(k_y) tau_y
    are degenerate on the whole line k_y=0, with a finite current J_y
    between the layers. tau_y is conserved, so these are two single bands
    that cross, and their whole weight is conventional."""
    g = geometry.square_lattice()
    g.r = np.array([[0., 0., 0.], [0., 0., 1.]]) # two layers
    g.r2xyz()
    lam = 0.4
    def f(r1, r2):
        dr = r2-r1
        if abs(dr[2]) < 1e-6 and abs(np.hypot(dr[0], dr[1])-1.) < 1e-6:
            return -1.0 # first neighbors inside a layer
        if (abs(abs(dr[2])-1.) < 1e-6 and abs(dr[0]) < 1e-6
                and abs(abs(dr[1])-1.) < 1e-6):
            return -lam/2.*dr[1]*dr[2] # lam sin(k_y) tau_y
        return 0.
    h = g.get_hamiltonian(fun=f)
    h.add_onsite(0.7)
    h.add_swave(0.3)
    out = sw.superfluid_weight_decomposition(h, nk=6, T=0.)
    D = sw.superfluid_weight(h, ks=sw._shifted_mesh(g, 2, 6), T=0.)
    assert np.max(np.abs(out["conventional"]-D)) < 1e-10, (out, D)
