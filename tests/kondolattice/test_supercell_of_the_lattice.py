"""A Kondo or Anderson lattice keeps the pairs of conduction and localized
sites of the cell it was built on. In a supercell of it, or in a ribbon
before the mean field, only the moments of one cell would hybridize, a
gapless state in place of the Kondo insulator, so both are refused, and so is
a cell of the same size with other lattice vectors or with the sites in
another order. The supercell of the conduction electrons is the way to write
the larger cell, and it has the energy of the unit cell. The ribbon and the
film of a converged mean field are ordinary Hamiltonians with its bands.
"""

import numpy as np
import pytest

from pyqula import films, geometry, multicell, ribbon
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.kondotk import cotunneling, spinonchi


def test_the_larger_cell_is_built_from_the_conduction_electrons():
    hc = geometry.chain().get_hamiltonian()
    kwargs = dict(J=3., filling=0.5, T=0.05, mf=(0.5, 0.),
                  return_total_energy=True)
    h1, e1 = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(
        nk=20, **kwargs)
    hs = KondoLatticeHamiltonian(hc.get_supercell(2))
    h2, e2 = hs.get_mean_field_hamiltonian(nk=10, **kwargs)
    assert np.min(np.abs(h2.hybridization)) > 1.  # every moment hybridizes
    assert abs(e2/2 - e1) < 1e-5
    assert h1.get_supercell(1).geometry.r.shape == h1.geometry.r.shape
    for h in (h1, KondoLatticeHamiltonian(hc), AndersonLatticeHamiltonian(hc)):
        for n in (2, [[2]]):
            with pytest.raises(NotImplementedError):
                h.get_supercell(n)
        with pytest.raises(NotImplementedError):
            h.set_finite_system(n=2)
    h = KondoLatticeHamiltonian(geometry.square_lattice().get_hamiltonian())
    with pytest.raises(NotImplementedError):
        ribbon.bulk2ribbon(h, n=3)


@pytest.mark.parametrize("lattice", [KondoLatticeHamiltonian,
                                     AndersonLatticeHamiltonian])
def test_another_cell_of_the_same_size(lattice):
    h = lattice(geometry.honeycomb_lattice().get_hamiltonian())
    for n in ([[1, 0], [0, 1]], [[1, 1], [0, 1]]): # c0, f0, c1, f1
        with pytest.raises(NotImplementedError):
            h.get_supercell(n)
    for n in (1, (1, 1)): # the cell itself
        r = h.get_supercell(n).geometry.r
        assert np.allclose(r - r[0], h.geometry.r - h.geometry.r[0])


def _chain_with_a_hole(lattice, energy, **kwargs):
    """The converged mean field of a modulated chain of 4 sites whose site 1
    has no moment, by two routes: with the moment removed, and with every
    moment and a coupling that is zero on that one"""
    g = geometry.chain().get_supercell(4)
    hc = g.get_hamiltonian()
    hc.add_onsite(lambda r: 0.2*np.sin(r[0] + 0.3))
    r1 = g.r[1]

    def coupling(rc, rm):
        if np.linalg.norm(rc - rm) > 0.1: return 0.
        return 0. if np.linalg.norm(rm - r1) < 0.1 else energy
    name = "J" if lattice is KondoLatticeHamiltonian else "V"
    h = lattice(hc)
    h.remove_sites([1, 1, 1, 1, 1, 0, 1, 1])
    h1 = h.get_mean_field_hamiltonian(**{name: energy}, nk=20, **kwargs)
    h2 = lattice(hc).get_mean_field_hamiltonian(**{name: coupling}, rcut=0.5,
            nk=20, **kwargs)
    return h1, h2


def test_a_kondo_lattice_without_one_moment():
    """The moments left keep their own conduction sites: their fields and
    their tunneling spectra are those of the lattice with the coupling of
    that moment switched off, where it is a free spin"""
    h1, h2 = _chain_with_a_hole(KondoLatticeHamiltonian, 3., T=0.05,
            conduction_electrons=3., mf=(1., 0.), tol=1e-8)
    assert np.min(np.abs(h1.hybridization)) > 1.
    assert np.allclose(h1.hybridization, h2.hybridization, atol=1e-6)
    kw = dict(energies=np.linspace(-1., 1., 5), delta=0.1, T=0., nk=20)
    d1 = h1.get_cotunneling_didv(site=[0, 1, 2], **kw)[1]
    d2 = h2.get_cotunneling_didv(site=[0, 2, 3], **kw)[1]
    assert np.max(np.abs(d1 - d2)) < 1e-5*np.max(d2)
    # the fields of a converged state are those of all its sites
    with pytest.raises(NotImplementedError):
        h1.remove_sites([1, 1, 1, 1, 0, 1, 1])


def test_an_anderson_lattice_without_one_orbital():
    h1, h2 = _chain_with_a_hole(AndersonLatticeHamiltonian, 0.8, U=4.)
    Z = h2.quasiparticle_weight
    assert np.allclose(h1.quasiparticle_weight, Z[[0, 2, 3]], atol=1e-5)
    assert np.min(h1.quasiparticle_weight) > 0.05


def _open_bands(h, axis, n, k):
    """Bands at k of n layers of h along the last lattice vector, axis,
    assembled from the hoppings of h without those that leave the layers"""
    hop = h.get_multihopping().get_dict()
    N = h.intra.shape[0]
    m = np.zeros((n*N, n*N), dtype=complex)
    for d, t in hop.items():
        phase = np.exp(2j*np.pi*np.dot(k[:axis], d[:axis]))
        for i in range(max(0, -d[axis]), min(n, n - d[axis])):
            j = i + d[axis]
            m[i*N:(i+1)*N, j*N:(j+1)*N] += phase*np.array(t)
    return np.linalg.eigvalsh(m)


def test_the_ribbon_and_the_film_of_a_converged_lattice():
    """They hold the bulk mean field, hybridization included, up to the
    edge, and the readouts of the moments refuse them, since the pairs are
    those of one unit cell"""
    hc = geometry.honeycomb_lattice().get_hamiltonian()
    hc.add_rashba(0.3)
    hc.add_exchange([0.1, 0.05, 0.2])
    hk = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=4.,
            filling=0.5, nk=6, T=0.05, mf=(2., 0.))
    assert np.min(np.abs(hk.hybridization)) > 1.
    hc = geometry.cubic_lattice().get_hamiltonian()
    hc.add_zeeman([0.1, 0.05, 0.2])
    ha = AndersonLatticeHamiltonian(hc).get_mean_field_hamiltonian(U=4.,
            V=1.5, nk=4, T=0.05)
    assert np.min(ha.quasiparticle_weight) > 0.1
    k = np.array([0.17, 0.31, 0.])
    for h, axis, cuts, readout in (
            (hk, 1, (ribbon.bulk2ribbon, multicell.bulk2ribbon),
                cotunneling.cotunneling_didv),
            (ha, 2, (lambda h, n: films.build(h, nz=n), multicell.bulk2film,
                lambda h, n: films.hamiltonian_film(h, nz=n)),
                spinonchi.spinon_spinchi)):
        e = _open_bands(h, axis, 3, k)
        for cut in cuts:
            hr = cut(h, n=3)
            assert hr.dimensionality == axis
            m = hr.get_dense().get_hk_gen()(k)
            assert np.allclose(np.linalg.eigvalsh(m), e, atol=1e-10)
            assert hr.temperature == h.temperature
            with pytest.raises(TypeError):
                readout(hr, energies=np.array([0.1, 0.2]))
