import numpy as np

from pyqula import geometry, kdos, green, algebra

ES = np.linspace(-0.4, 0.4, 5)
DELTA = 0.05


def _chain():
    """A chain with an in-plane exchange field, so sx is off-diagonal and
    its projected surface DOS is nonzero."""
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_exchange([0.4, 0., 0.])
    return h


def _reference(h, name):
    op = np.array(h.get_operator(name).get_matrix().todense())
    out = []
    for e in ES:
        gs, sf = green.green_renormalization(h.intra, h.inter, energy=e,
                                             delta=DELTA)
        out.append(-algebra.trace(sf @ op).imag)
    return np.array(out)


def _surface_dos(h, operator, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kdos.write_surface_1d(h, energies=ES, delta=DELTA, operator=operator)
    return np.genfromtxt("SURFACE_DOS.OUT").T[1]


def test_offdiagonal_operator_is_a_matrix_product(tmp_path, monkeypatch):
    """gs and sf are plain ndarrays, so `algebra.trace(gs*op)` was an
    elementwise product and the projected DOS was sum_i g[i,i]*op[i,i] --
    identically zero for any off-diagonal operator. sz, being diagonal,
    happened to come out right."""
    h = _chain()
    out = _surface_dos(h, h.get_operator("sx"), tmp_path, monkeypatch)
    assert np.max(np.abs(out - _reference(h, "sx"))) < 1e-8
    assert np.max(np.abs(out)) > 1e-3  # and it is not identically zero


def test_surface_kdos_of_a_3d_crystal_is_labelled_along_the_path():
    """On the surface of the cubic lattice each parallel momentum is a chain
    along the normal, whose surface Green's function is
    (z - sqrt(z^2-4))/2 with z = w + i delta - e_k and the branch that
    decays. The path keeps the first component of k fixed, and the label is
    the position along the path, so that each momentum has its own"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    kpath = [[0.2, 0., 0.], [0.2, 0.3, 0.], [0.2, 0.5, 0.]]
    es = np.linspace(-5., 3., 9)
    (k, e, ds, db) = h.get_surface_kdos(energies=es, delta=0.1, kpath=kpath,
                                        write=False)
    assert np.allclose(k.reshape((3, 9))[:, 0], [0., 1./3., 2./3.])
    for (i, kp) in enumerate(kpath):
        ek = 2*np.cos(2*np.pi*kp[0]) + 2*np.cos(2*np.pi*kp[1])
        z = es + 0.1j - ek
        gs = (z - np.sqrt(z - 2.)*np.sqrt(z + 2.))/2.
        mask = np.isclose(k, i/3.) # the rows of this momentum
        assert np.allclose(e[mask], es)
        assert np.max(np.abs(ds[mask] + gs.imag)) < 1e-5
