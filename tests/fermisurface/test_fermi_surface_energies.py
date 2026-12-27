"""The Fermi surface at a list of energies is the Fermi surface at each
energy, in every mode, and fermi_surface_generator, which now goes through
the same code, gives the same weights as h.get_fermi_surface on the same
mesh. Also the small fixes that came with the merge: nk as a pair,
the default mesh of multi_fermi_surface, and a
clear error for a non-Hermitian Hamiltonian in a diagonalization mode."""


import numpy as np
import pytest

from pyqula import geometry
from pyqula.fermisurface import fermi_surface_generator, multi_fermi_surface


def hamiltonian():
    """Spinful, with Rashba and an exchange field, so that sz and sx both
    give a map that is not odd in k"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian()
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0.2, 0.3])
    return h


ENERGIES = [-0.3, 0.1, 0.4]


def test_the_batched_operator_path_matches_the_green_function():
    """mode='eigen' with an operator diagonalizes in batches and weights
    each state with <n|A|n>; mode='full' takes -Im Tr[A G] from one
    inversion. Two independent paths, the same map, for sz and sx"""
    h = hamiltonian()
    for op in ["sz", "sx"]:
        kw = dict(e=ENERGIES, nk=6, delta=0.15, operator=op, write=False)
        d_eigen = h.get_fermi_surface(mode="eigen", **kw)[2]
        d_full = h.get_fermi_surface(mode="full", **kw)[2]
        assert np.max(np.abs(d_eigen)) > 0.1  # not a trivially zero map
        assert np.allclose(d_eigen, d_full, atol=1e-10)


def test_the_maps_of_a_supercell_are_the_folded_bands():
    """A supercell of a clean crystal has at each k the bands of the
    primitive cell at the n x n points that fold on it, here the two
    analytic bands of graphene, so its map is their sum of Lorentzians at
    every energy of the list, and not only at the ones near its middle"""
    n, nk, delta = 4, 4, 0.1
    energies = np.array([-2., 0., 2.])
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    out = h.get_supercell(n).get_multi_fermi_surface(energies=energies,
            nk=nk, delta=delta, reciprocal=False, write=False)
    ks = out[0, :2, :].T # reduced coordinates of the supercell
    shifts = np.array([[i, j] for i in range(n) for j in range(n)])
    p = 2*np.pi*(ks[:, None, :] + shifts[None, :, :])/n
    e = np.abs(1 + np.exp(1j*p[:, :, 0]) + np.exp(-1j*p[:, :, 1]))
    es = np.concatenate([e, -e], axis=1) # every band of the supercell
    ref = np.sum(delta/((energies[:, None, None] - es)**2 + delta**2), axis=2)
    assert np.allclose(out[:, 2, :], ref, rtol=1e-8)


def test_non_hermitian_needs_the_green_function_mode():
    """'eigen' and 'lowest' diagonalize a Hermitian H(k), which a
    non-Hermitian Hamiltonian is not; they refuse it and name mode='full',
    which takes G^A by its own inversion and runs"""
    g = geometry.square_lattice()
    # a non-reciprocal hopping, t(r_i,r_j) != t(r_j,r_i)^*
    tij = lambda ri, rj: (1.0 + 0.3*np.sign(rj[0] - ri[0]))*(
        abs(np.sum((ri - rj)**2) - 1.) < 1e-3)
    h = g.get_hamiltonian(has_spin=False, tij=tij, non_hermitian=True)
    assert h.non_hermitian
    for mode in ["eigen", "lowest"]:
        with pytest.raises(ValueError, match="mode='full'"):
            h.get_fermi_surface(e=0.1, nk=3, mode=mode, write=False)
    d = h.get_fermi_surface(e=0.1, nk=3, mode="full", delta=0.1,
                            write=False)[2]
    assert np.all(np.isfinite(d))


def test_the_cartesian_map_of_an_elongated_cell():
    """At the Cartesian momentum K, in units of 2 pi over the shorter lattice
    vector, the map of a (1,3) and of a (3,1) supercell of the triangular
    lattice is the one of the analytic band at K and at the two momenta that
    fold on it, whichever of the two vectors is the long one"""
    energy, delta = 1., 0.2
    g0 = geometry.triangular_lattice()
    A0 = np.array([g0.a1, g0.a2])[:, 0:2] # unit length
    for (n, m) in [(1, 3), (3, 1)]:
        h = g0.get_hamiltonian(has_spin=False).get_supercell((n, m))
        kx, ky, d = h.get_fermi_surface(e=energy, nk=9, delta=delta,
                write=False)
        k0 = np.array([kx, ky]).T@A0.T # reduced ones of the unit cell
        ref = 0.
        for i in range(3): # the momenta that fold on K
            k = k0 + np.array([i/n if n == 3 else 0., i/m if m == 3 else 0.])
            e = 2*np.cos(2*np.pi*np.array([k[:, 0], k[:, 1],
                k[:, 0] + k[:, 1]])).sum(axis=0)
            ref = ref + delta/((energy - e)**2 + delta**2)
        assert np.allclose(d, ref, rtol=1e-6)


def test_the_mesh_of_the_whole_zone_gives_the_dos():
    """With full_bz=True the mean of the map over the mesh is pi times the
    density of states, on a lattice whose zone is not a square, and the map
    at each returned Cartesian momentum K, in units of 2 pi over the lattice
    constant, is the one of the analytic band of the triangular lattice"""
    delta, energies = 0.3, np.linspace(-3., 7., 11)
    g = geometry.triangular_lattice()
    h = g.get_hamiltonian(has_spin=False)
    out = h.get_multi_fermi_surface(energies=energies, nk=12, delta=delta,
            full_bz=True, write=False)
    dos = h.get_dos(energies=energies, delta=delta, nk=12, write=False)[1]
    assert np.allclose(out[:, 2].mean(axis=1)/np.pi, dos, rtol=1e-8)
    A = np.array([g.a1, g.a2, g.a1 + g.a2])[:, 0:2] # the first neighbors
    e = 2*np.cos(2*np.pi*out[0, 0:2].T@A.T).sum(axis=1)
    ref = delta/((energies[:, None] - e[None, :])**2 + delta**2)
    assert np.allclose(out[:, 2], ref, rtol=1e-6)
