"""The operator "mass" is the Laplacian of the band energy with respect to
the Cartesian momentum, sum_a d^2E/dk_a^2. The oracle is a finite difference
of the energies, which holds the coupling between the bands."""
import numpy as np
import pytest

from pyqula import geometry


def laplacian(h, k, dk=1e-3):
    """Finite-difference Laplacian of every band, along x, y and z"""
    g = h.geometry
    f = h.get_dense().get_hk_gen()
    A = np.array([g.a1, g.a2, g.a3])[0:g.dimensionality]
    def e(K): # K is the Cartesian momentum
        x = np.zeros(3)
        x[0:len(A)] = A@K/(2.*np.pi)
        return np.linalg.eigvalsh(np.array(f(np.array(k) + x)))
    return sum((e(dk*u) + e(-dk*u) - 2.*e(0.*u))/dk**2 for u in np.eye(3))


@pytest.mark.parametrize("lattice", ["bichain", "honeycomb_lattice",
        "diamond_lattice"])
def test_mass_operator_is_the_laplacian_of_the_bands(lattice):
    g = getattr(geometry, lattice)()
    h = g.get_hamiltonian(tij=[1., 0.3])
    h.add_onsite(lambda r: 0.4*r[0]) # the sites are different
    h.add_rashba(0.3)
    h.add_zeeman([0.1, 0.2, 0.3])
    k = [x if i < g.dimensionality else 0. for i, x in
         enumerate([0.12, 0.23, 0.34])]
    (_, _, c) = h.get_bands(kpath=[k], operator="mass", write=False)
    assert np.max(np.abs(np.array(c) - laplacian(h, k))) < 1e-4


def test_mass_of_a_folded_band():
    """2 cos k of the chain has the curvature -2 at k=0, and so has the band
    in the doubled cell, next to the folded one with +2, in any units of the
    lattice and with the two spins degenerate"""
    h = geometry.chain().get_hamiltonian().get_supercell(2)
    (_, e, c) = h.get_bands(kpath=[[0., 0., 0.]], operator="mass",
            write=False)
    assert np.max(np.abs(np.array(e) - [-2., -2., 2., 2.])) < 1e-10
    assert np.max(np.abs(np.array(c) - [2., 2., -2., -2.])) < 1e-10


def test_mass_operator_belongs_to_its_hamiltonian():
    """The operator keeps the bands it was built from when the Hamiltonian
    is changed afterwards, at a k-point it has seen and at a new one"""
    h = geometry.bichain().get_hamiltonian()
    ks = [[0.1, 0., 0.], [0.3, 0., 0.]]
    op, op0 = h.get_operator("mass"), h.copy().get_operator("mass")
    v = np.identity(h.intra.shape[0])
    op(v, k=ks[0]) # the k-point it has seen
    h.add_sublattice_imbalance(1.)
    for k in ks:
        assert np.max(np.abs(op(v, k=k) - op0(v, k=k))) < 1e-12
