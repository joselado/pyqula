"""The Fermi surface at a list of energies is the Fermi surface at each
energy, in every mode, and fermi_surface_generator, which now goes through
the same code, gives the same weights as h.get_fermi_surface on the same
mesh. Also the small fixes that came with the merge: nk as a pair,
DOS.OUT of multi_fermi_surface inside its folder, its default mesh, and a
clear error for a non-Hermitian Hamiltonian in a diagonalization mode."""

import os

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


@pytest.mark.parametrize("mode", ["eigen", "full", "lowest"])
@pytest.mark.parametrize("operator", [None, "sz"])
def test_a_list_of_energies_is_each_energy_alone(mode, operator):
    """One call with e=[e1,e2,e3] gives the three single-energy maps as
    its three columns. For mode='lowest' num_waves covers every state: a
    window of fewer states is centered in the middle of the list for the
    list and at each energy alone, so the two keep different states, and
    the Lorentzian tails of the states left out differ"""
    h = hamiltonian()
    kw = dict(nk=6, delta=0.15, mode=mode, operator=operator, write=False,
              k0=[0.13, 0.29])
    if mode == "lowest": kw["num_waves"] = h.intra.shape[0] - 1
    kx, ky, many = h.get_fermi_surface(e=ENERGIES, **kw)
    assert many.shape == (len(kx), len(ENERGIES))
    for i, e in enumerate(ENERGIES):
        one = h.get_fermi_surface(e=e, **kw)[2]
        assert one.shape == (len(kx),)
        assert np.allclose(many[:, i], one, atol=1e-10)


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


@pytest.mark.parametrize("operator", [None, "sz"])
def test_generator_is_the_fermi_surface_at_many_energies(operator):
    """fermi_surface_generator and h.get_fermi_surface share the mesh, the
    change of basis and the weight, so with the same delta they agree"""
    h = hamiltonian()
    es, rs, d0 = fermi_surface_generator(h, energies=ENERGIES, nk=6,
                                         delta=0.15, operator=operator)
    kx, ky, d1 = h.get_fermi_surface(e=ENERGIES, nk=6, delta=0.15,
                                     operator=operator, write=False)
    assert np.allclose(rs[:, 0], kx) and np.allclose(rs[:, 1], ky)
    assert np.allclose(d0, d1, atol=1e-10)


def test_nk_as_a_pair():
    """nk=(nx,ny) gives an nx x ny mesh, and the automatic delta is set by
    the coarser axis, as it is for nk=min(nx,ny)"""
    h = hamiltonian()
    kx, ky, d = h.get_fermi_surface(e=0.1, nk=(4, 6), write=False)
    assert d.shape == (24,)
    assert len(np.unique(kx)) == 4 and len(np.unique(ky)) == 6
    d_ref = h.get_fermi_surface(e=0.1, nk=(4, 6), delta=6./4, write=False)[2]
    assert np.allclose(d, d_ref)


def test_multi_fermi_surface_writes_dos_in_its_folder(tmp_path, monkeypatch):
    """DOS.OUT goes inside output_folder with the maps, not in the
    working directory; and without nk the mesh follows delta=6/nk"""
    monkeypatch.chdir(tmp_path)
    h = geometry.triangular_lattice().get_hamiltonian()
    out = multi_fermi_surface(h, energies=[0.0, 0.5], delta=0.5,
                              output_folder="MFS", write=True)
    assert os.path.isfile(os.path.join("MFS", "DOS.OUT"))
    assert not os.path.isfile("DOS.OUT")
    assert out.shape == (2, 3, 12 * 12)  # nk=6/0.5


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


def test_qtci_with_a_list_of_energies():
    """backend='qtci' with a list of energies interpolates each energy on
    its own, so each column is the single-energy qtci map"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    kw = dict(nk=16, delta=0.3, backend="qtci", tolerance=1e-3, write=False)
    many = h.get_fermi_surface(e=[0.3, 0.6], **kw)[2]
    for i, e in enumerate([0.3, 0.6]):
        assert np.allclose(many[:, i], h.get_fermi_surface(e=e, **kw)[2])
