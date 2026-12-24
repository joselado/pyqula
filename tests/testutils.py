import contextlib

import numpy as np

SCF_MAXERROR = 1e-8  # convergence threshold shared by the SCF invariance tests


@contextlib.contextmanager
def temporary_attr(module, name, value):
    """Temporarily set `module.name = value`, restoring the original value
    afterward even if the wrapped block raises."""
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def random_hermitian_hamiltonian(geometry_factory, supercell=None):
    """Build a Hamiltonian from `geometry_factory()` with a random Hermitian
    intra-cell block, as used by the mode-consistency tests."""
    g = geometry_factory()
    if supercell is not None:
        g = g.get_supercell(supercell)
    h = g.get_hamiltonian()
    m = np.random.random(h.intra.shape) + 1j * np.random.random(h.intra.shape)
    h.intra = m + np.conjugate(m).T
    return h


def assert_all_consistent(outs, tol, label):
    """Assert every array in `outs` agrees with their mean to within `tol`."""
    outs = np.array(outs)
    mout = np.mean(outs, axis=0)
    diffs = [np.sum(np.abs(o - mout)) for o in outs]
    assert np.max(diffs) < tol, f"{label} disagree: {diffs}"


def gapped_ionic_chain(nsuper=1, stagger=0.9):
    """A gapped 1D chain: a 2*nsuper-site cell with a staggered onsite
    potential, so that half filling is insulating and an electron-hole pair
    basis is well defined. nsuper>1 describes the exact same physical
    system with a larger unit cell, which is what the BSE folding test
    relies on."""
    from pyqula import geometry
    g = geometry.chain().supercell(2 * nsuper)
    h = g.get_hamiltonian(has_spin=True)
    # positions are half-integers, so r[0]-0.5 is the integer site index
    h.add_onsite(lambda r: stagger * (-1) ** int(round(r[0] - 0.5)))
    return h.get_multicell().get_dense()


def gapped_honeycomb(spinful=True, mass=0.8):
    """A gapped 2D semiconductor: honeycomb with a sublattice imbalance"""
    from pyqula import geometry
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=spinful)
    h.add_sublattice_imbalance(mass)
    return h.get_multicell().get_dense()


@contextlib.contextmanager
def gpu_backend(enabled=True):
    """Run the block with the package-wide CPU/GPU switch set one way, and
    restore it afterwards. The switch (pyqula.gpu) replaced the per-call
    kpm_cpugpu/chi_cpugpu arguments, so a test comparing the two backends
    toggles it around each call instead of passing a keyword"""
    from pyqula import gpu
    old = gpu.get_gpu()
    gpu.set_gpu(bool(enabled))
    try:
        yield
    finally:
        gpu.set_gpu(old)


def with_semiconductor(h, gap, t, shift=0.):
    """The spinful honeycomb Hamiltonian h, shifted in energy, next to a
    decoupled layer of the same dimension: a semiconductor with its direct
    gap at Gamma, and bands of bandwidth 9*t with opposite sign"""
    from pyqula.algebra import todense
    from pyqula.multihopping import MultiHopping
    h1 = h.get_multicell()
    d = h1.get_hopping_dict()
    s = np.diag([1., 1., -1., -1.])
    layer = {(0, 0, 0): (gap/2. + 6.*t)*s}
    for (i, j) in [(1, 0), (0, 1), (1, 1)]: # the six second neighbors
        layer[(i, j, 0)] = layer[(-i, -j, 0)] = -t*s
    out = dict()
    for key in set(d) | set(layer):
        m = np.zeros((8, 8), dtype=np.complex128)
        if key in d: m[0:4, 0:4] = todense(d[key])
        if key in layer: m[4:8, 4:8] = layer[key]
        out[key] = m
    out[(0, 0, 0)][0:4, 0:4] += shift*np.identity(4)
    g = h.geometry.copy()
    g.r = np.concatenate([g.r, g.r + np.array([0., 0., 3.])])
    g.r2xyz()
    g.has_sublattice = False
    hs = g.get_hamiltonian(tij=[0.]).get_multicell()
    hs.set_multihopping(MultiHopping(out))
    return hs
