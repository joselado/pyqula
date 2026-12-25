"""The spin spiral in the unit cell of the lattice (h.generate_spin_spiral)
against the supercell where the exchange field turns from site to site."""
import numpy as np
import pytest

from pyqula import geometry, magneticexchange, response


def _insulator(pairing=0.):
    """A chain with two sites per cell, gapped by an ionic term, with a
    Rashba coupling, which along x conserves the spin along y. The sites of
    a cell are not at the same distance from its two neighbors along x, and
    the height puts the closest one at distance 1, where the Rashba acts"""
    g = geometry.bichain()
    g.r[:, 0] = g.r[:, 0] + [0.1, -0.1]
    g.r[:, 2] = [0.3, -0.3]
    g.r2xyz()
    g.get_fractional()
    h = g.get_hamiltonian(tij=lambda r1, r2: (0.6 < abs(r1[0]-r2[0]) < 1.4)
            *abs(r1[0]-r2[0]))
    h.add_rashba(0.3)
    h.add_onsite(lambda r: 0.8*np.sign(r[0]))
    h.add_onsite(0.1)
    if pairing: h.add_swave(pairing)
    return h


def _turning_field(q, n, B=0.7, fractional=True, pairing=0.):
    """n cells of the insulator, with a field in the xz plane that turns
    about y by 2 pi q per cell, from site to site or from cell to cell"""
    h = _insulator(pairing)
    f = np.array(h.geometry.frac_r)[:, 0]
    hs = h.get_supercell(n).get_dense()
    x = np.repeat(np.arange(n), 2) + (np.tile(f, n) if fractional else 0.)
    phi = 2*np.pi*q*x
    hs.add_zeeman(B*np.array([np.cos(phi), 0*phi, np.sin(phi)]).T)
    return hs


def _bands(h, k):
    return np.linalg.eigvalsh(np.array(h.get_hk_gen()([k, 0., 0.])))


def test_the_spiral_is_the_supercell_with_the_turning_field():
    """After three cells of a spiral with q=1/3 the spinor has turned by 2 pi
    and changed its sign, so the momentum K of the supercell is K+1/2 of the
    one that folds the cells. A singlet pairing is the same in every spin
    frame"""
    for (fractional, pairing) in [(True, 0.), (False, 0.), (True, 0.2)]:
        h = _insulator(pairing)
        h.generate_spin_spiral(vector=[0., 1., 0.], qspiral=[1/3, 0., 0.],
                fractional=fractional)
        h.add_zeeman([0.7, 0., 0.])
        hs = _turning_field(1/3, 3, fractional=fractional, pairing=pairing)
        for K in (0.1, 0.33):
            e = [_bands(h, (K+0.5+n)/3) for n in range(3)]
            assert np.max(np.abs(np.sort(np.concatenate(e))
                    - _bands(hs, K))) < 1e-10


def test_the_energy_of_a_spiral_at_a_wavevector():
    """energy_qvector(q) of the response map is the energy per cell of the
    supercell with the field of wavevector q"""
    energy = response.energy_qvector_generator(_insulator(),
            j=[0.7, 0., 0.], r=[0., 1., 0.], nk=60)
    e = energy(q=np.array([1/3, 0., 0.]))
    assert abs(e - energy(q=np.zeros(3))) > 1e-2
    es = _turning_field(1/3, 3).get_total_energy(nk=30)
    assert abs(e - es/3) < 1e-6


def test_the_exchange_from_a_spiral_is_the_one_from_a_supercell():
    h = geometry.bichain().get_hamiltonian()
    h.add_onsite(lambda r: 0.1 + 0.8*np.sign(r[0]))
    J = [magneticexchange.NN_exchange(h, J=0.7, nk=40, mode=mode)
            for mode in ("spiral", "supercell")]
    assert abs(J[1]) > 1e-3
    assert abs(J[0] - J[1]) < 1e-6


def test_a_rashba_bond_has_no_spiral_unit_cell():
    """In two dimensions the Rashba coupling conserves no spin component, so
    in the spiral frame it is another bond in each cell, and the bands of one
    cell would be wrong"""
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_rashba(0.4)
    with pytest.raises(ValueError):
        h.generate_spin_spiral(qspiral=[1/3, 0., 0.])


def test_a_long_spiral_turns_the_spin():
    """In the frame of the spiral the two spins of a chain move with k+q/2
    and k-q/2, for a spiral of any period, one of thousands of cells too"""
    (q, k) = (3e-4, 0.2)
    h = geometry.chain().get_hamiltonian()
    h.generate_spin_spiral(qspiral=[q, 0., 0.])
    h.add_exchange([0., 0., 0.5])
    e = [2*np.cos(2*np.pi*(k + s*q/2)) + s*0.5 for s in (1, -1)]
    assert np.max(np.abs(_bands(h, k) - np.sort(e))) < 1e-10
@pytest.mark.parametrize("mode", ["spiral", "supercell"])
def test_the_exchange_at_a_filling_does_not_depend_on_the_zero_of_energy(mode):
    """A constant onsite energy only moves the zero of energy, and filling=
    fixes the Fermi level"""
    J = []
    for shift in (0., 0.5):
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_onsite([0.8 + shift, -0.8 + shift])
        J.append(magneticexchange.NN_exchange(h, J=0.5, nk=8, mode=mode,
                filling=0.3))
    assert abs(J[0]) > 1e-3
    assert abs(J[0] - J[1]) < 1e-6
