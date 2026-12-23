import numpy as np

from pyqula import geometry
from pyqula import topology
from testutils import temporary_attr


def _symmetric_kpath(n=15):
    """k-path that visits every point together with its opposite, so the
    parity of a k-resolved quantity can be read off pair by pair."""
    ks = []
    for t in np.linspace(0.05, 0.6, n):
        ks.append([t, t / 2., 0.])
        ks.append([-t, -t / 2., 0.])
    return np.array(ks)


def _berry(mass, kpath):
    """Plain and valley-projected Berry curvature of a gapped honeycomb."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(mass)
    op = h.get_operator("valley", projector=True)
    with temporary_attr(topology.parallel, "cores", 1):
        (x1, y1) = topology.write_berry(h, kpath=kpath)
        (x, y) = topology.write_berry(h, kpath=kpath, operator=op)
    return np.array(y1), np.array(y)


def test_berry_curvature_is_odd_in_k_and_its_valley_projection_is_even(tmp_path,
                                                                       monkeypatch):
    """A sublattice imbalance gaps graphene without breaking time reversal,
    so the Berry curvature is odd in k -- the two valleys carry opposite
    curvature and the total Chern number is zero. Projecting onto the valley
    operator flips the sign of one valley's contribution, making the
    projected curvature *even* in k and leaving a finite valley Chern
    number whose sign follows the sign of the mass.

    The old assertion was sum(y1) over the k-path, which is zero for any
    time-reversal-symmetric Hamiltonian on a symmetric path -- and in fact
    for any mass, because the curvature cancels pointwise between k and -k.
    Asserting the cancellation pointwise, and the parity of the projected
    curvature, is what that sum was only a shadow of.

    The magnitude bound is analytic too: a massive Dirac cone peaks at
    |Omega| ~ v_F^2/(2 m^2), which is of order unity for v_F = 3t/2 and
    m = 0.6, and would fall by four orders of magnitude for a mass a
    hundred times larger."""
    monkeypatch.chdir(tmp_path)  # write_berry writes BERRY_CURVATURE.OUT to cwd
    mass = 0.6
    kpath = _symmetric_kpath()
    (y1, y) = _berry(mass, kpath)

    # plain curvature: odd in k, hence zero Chern number
    assert np.allclose(y1[0::2], -y1[1::2], atol=1e-6 * np.max(np.abs(y1)))
    # valley-projected curvature: even in k, and finite
    assert np.allclose(y[0::2], y[1::2], atol=1e-6 * np.max(np.abs(y)))
    assert np.max(np.abs(y)) > 1.0
    assert np.sum(y) > 1.0

    # reversing the mass reverses the valley Chern number
    (y1m, ym) = _berry(-mass, kpath)
    assert np.allclose(ym, -y, atol=1e-6 * np.max(np.abs(y)))


def test_valley_berry_density_does_not_depend_on_the_cell():
    """The spatially resolved valley Berry density is a property of the
    crystal. On a 2x2 supercell of a gapped honeycomb every site of a
    sublattice has the same value, by translation symmetry, and moving one
    site by a lattice vector, the same crystal, changes nothing. The valley
    operator is a second-neighbor hopping, so it has to be taken in the
    canonical Bloch gauge of the Green's function, where the phases come
    from the positions of the sites and not from their cells"""
    from pyqula.topologytk.green import berry_green_rmap_kpoint
    k = [0.1, 0.27, 0.]
    ds = []
    for move in (False, True):
        g = geometry.honeycomb_lattice().get_supercell(2)
        if move: # the same crystal, site 3 in the next cell
            g.r[3] = g.r[3] + g.a1
            g.r2xyz()
            g.get_fractional()
        h = g.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(0.3)
        d = berry_green_rmap_kpoint(h, k=k, operator=h.get_operator("valley"),
                integral=False, energy=0., delta=0.05)
        ds.append(np.real(np.array(d)))
    d0, d1 = ds
    s = g.sublattice
    for d in (d0, d1):
        assert np.ptp(d[s > 0]) < 1e-8 and np.ptp(d[s < 0]) < 1e-8
    assert abs(d0[0]) > 1e-2 # a finite density, not a trivial zero
    assert np.max(np.abs(d1 - d0)) < 1e-8


def test_valley_berry_density_of_a_supercell_on_a_kmesh():
    """The 1x1 cell at nk=4 and the 2x2 cell at nk=2 have the same k-points
    of the same crystal, so the valley Berry density averaged over the mesh
    has the same sum, and the equivalent sites have the same value"""
    out = []
    for (n, nk) in ((1, 4), (2, 2)):
        g = geometry.honeycomb_lattice().get_supercell(n)
        h = g.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(0.6)
        d = np.real(topology.Omega_rmap(h, nk=nk, operator="valley",
                integral=False, energy=-0.8, delta=0.1, write=False))
        s = g.sublattice
        assert np.ptp(d[s > 0]) < 1e-8 and np.ptp(d[s < 0]) < 1e-8
        out.append(np.sum(d))
    assert abs(out[0]) > 1e-2
    assert abs(out[1] - out[0]) < 1e-3*abs(out[0])
