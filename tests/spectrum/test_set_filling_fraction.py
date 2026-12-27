"""set_filling at a filling between two whole numbers of states.

The Fermi level goes on the level that holds the fraction and h keeps
the filling, so the readouts fill that level in part: on the 12 states of
a small island set_filling(0.3) then get_filling() gives 0.3, where it
used to give the rounded 4/12. A whole count keeps the cut of before, bit
for bit.
"""
import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("filling", [0.3123])
def test_a_metal_keeps_a_fractional_filling(filling):
    """A spinful square lattice on a 10x10 mesh, 200 states, at a count
    between two whole numbers"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 0.3])
    h.set_filling(filling, nk=10)
    assert abs(h.get_filling(nk=10) - filling) < 1e-12


@pytest.mark.parametrize("t", [2700.])
def test_the_partly_filled_level_has_no_energy_unit(t):
    """The occupations do not depend on the unit of energy: with the
    hopping in eV or in meV the filling read back, the charge of the
    density matrix and the moment are the same"""
    def readouts(t):
        h = geometry.triangular_lattice().get_hamiltonian(tij=[t])
        h.add_zeeman([0., 0., 0.5*t])
        h.set_filling(0.31, nk=12)
        return [h.get_filling(nk=12), h.get_vev(nk=12)[0]/2.,
                h.get_magnetization(nk=12)[0, 2]]
    out = readouts(t)
    assert np.allclose(out[:2], 0.31, atol=1e-10)
    assert np.allclose(out, readouts(1.), atol=1e-10)


def test_the_partly_filled_level_of_a_narrow_band_far_from_zero():
    """The shift of a narrow band by a large onsite energy leaves the
    rounding of that energy, 1e-14, and the level is still found"""
    h = geometry.chain().get_hamiltonian(tij=[1e-3])
    h.add_onsite(37.7)
    h.set_filling(0.35, nk=10)
    assert abs(h.get_filling(nk=10) - 0.35) < 1e-10
    assert abs(h.get_vev(nk=10)[0]/2. - 0.35) < 1e-10


def test_a_supercell_holds_the_charge_of_its_unit_cell():
    """The supercell of n cells on the mesh nk/n has the Bloch states of
    the unit cell on nk, so it holds the same charge per site in the partly
    filled level: 3 states below zero and 2 at zero of 10 hold 3.5
    electrons at filling 0.35"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.set_filling(0.35, nk=10)
    hs = h.get_supercell(2)
    assert abs(np.sum(hs.get_vev(nk=5))/2. - 0.35) < 1e-10
    assert abs(hs.get_filling(nk=5) - 0.35) < 1e-10


def test_extra_electrons_of_a_nambu_hamiltonian_without_pairing():
    """extrae counts electrons, so with the Nambu degree of freedom and no
    pairing the Fermi level is the one of the normal state"""
    onsites = []
    for nambu in [False, True]:
        h = geometry.chain().get_hamiltonian()
        if nambu: h.turn_nambu()
        h.set_filling(0.3, nk=40, extrae=0.5) # 0.3 + 0.5/2 = 0.55
        assert abs(h.get_filling(nk=40) - 0.55) < 1e-10
        onsites.append(np.real(h.intra[0, 0]))
    assert abs(onsites[0] - onsites[1]) < 1e-10


@pytest.mark.parametrize("nambu", [False, True])
def test_the_filling_is_the_one_at_the_temperature_given(nambu):
    """With T= the Fermi-Dirac count at T gives the filling, here 6.6
    electrons in the 20 states of the mesh"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.4)
    if nambu: h.turn_nambu()
    h.set_filling(0.33, nk=10, T=0.5)
    h.remove_nambu()
    es = np.linalg.eigvalsh([h.get_hk_gen()(k)
        for k in h.geometry.get_kmesh(nk=10)])
    assert abs(np.mean(1./(1. + np.exp(es/0.5))) - 0.33) < 1e-9


def test_a_paired_state_holds_the_filling():
    """The charge of a superconductor is the one of the BCS formula,
    n = <1-xi/sqrt(xi^2+Delta^2)>/2, and not the one of its normal state.
    On the Lieb lattice, with the flat band at the level of the normal
    state, set_filling and get_fermi4filling give the chemical potential at
    which the formula, with the bands written by hand, holds 0.4"""
    nk, D, nu = 10, 0.5, 0.4
    k = 2*np.pi*np.arange(nk)/nk
    kx, ky = np.meshgrid(k, k)
    w = np.sqrt(np.maximum(0., 4 + 2*np.cos(kx) + 2*np.cos(ky)))
    h = geometry.lieb_lattice().get_hamiltonian()
    h.add_swave(D)
    mu = h.get_fermi4filling(nu, nk=nk)
    xi = np.array([w, -w, 0*w]) - mu
    assert abs(np.mean(1. - xi/np.sqrt(xi**2 + D**2))/2. - nu) < 1e-6
    h.set_filling(nu, nk=nk)
    assert abs(h.get_filling() - nu) < 1e-6  # on the mesh of set_filling


def test_a_nodal_state_holds_the_filling():
    """A d-wave state on a mesh with points on its nodes, where the charge
    jumps with the chemical potential. At half filling the level is the
    onsite energy, by particle-hole symmetry, and the state at the node is
    filled by half. At 0.23 a jump holds the filling too. The level of T=0
    does not depend on the temperature that a mean field left on h"""
    nk = 12
    h0 = geometry.square_lattice().get_hamiltonian()
    h0.add_onsite(0.3)
    h0.add_pairing(mode="dx2y2", delta=0.4)
    for nu in [0.5, 0.23]:
        h = h0.copy()
        h.set_filling(nu, nk=nk)
        assert abs(h.get_vev(nk=nk)[0]/2. - nu) < 1e-8
        assert abs(h.get_filling() - nu) < 1e-8
        mu = h0.get_fermi4filling(nu, nk=nk)
        if nu == 0.5: assert abs(mu - 0.3) < 1e-10
        h = h0.copy()
        h.temperature = 0.2
        assert abs(h.get_fermi4filling(nu, nk=nk) - mu) < 1e-10


def test_the_electron_hole_doubling_keeps_a_partly_filled_level():
    """Without a pairing the Nambu form of a metal is the same state, so its
    charge and its moment are the ones of the normal state, 38.4 electrons in
    the 128 states of the mesh, at T=0 and at a finite one. The
    holes hold what the electrons leave, one per orbital in all. The filling
    can be set before or after the doubling"""
    nk, nu = 8, 0.3
    h = geometry.square_lattice().get_hamiltonian(tij=[1., 0.3])
    h.add_exchange([0.1, 0., 0.2])
    hn = h.copy()
    h.set_filling(nu, nk=nk)
    after = h.copy()
    after.setup_nambu_spinor()
    hn.setup_nambu_spinor()
    hn.set_filling(nu, nk=nk)
    for h2 in (after, hn):
        for T in (None, 0., 0.1):
            kw = dict(nk=nk, T=T)
            assert abs(h2.get_filling(**kw) - nu) < 1e-9
            assert abs(h2.get_vev(**kw)[0]/2. - nu) < 1e-9
            m, m2 = h.get_magnetization(**kw), h2.get_magnetization(**kw)
            assert np.max(np.abs(m)) > 0.05
            assert np.max(np.abs(m - m2)) < 1e-9
            dm = np.array(h2.get_density_matrix(**kw))
            assert abs(np.trace(dm) - 2.) < 1e-9
