"""The conductance of a normal-superconductor junction does not depend on
which side the superconductor is.

didv_BdG takes the Andreev reflection of the normal lead. The normal lead
was chosen from the onsite pairing of the left lead alone, so a p-wave
lead, whose pairing lives on the bonds, was taken as the normal one when
it was on the left. The oracle is the mirror symmetry of the two-terminal
junction, and the BTK limit of a transparent contact inside the gap, two
per channel."""
import numpy as np

from pyqula import geometry, heterostructures


def test_a_p_wave_lead_on_the_left_gives_the_mirror_conductance():
    """build(P, N) gave 6.6e-12 and build(N, P) gave 3.99999 at E=0.05"""
    hn = geometry.chain().get_hamiltonian(has_spin=True)
    hn.add_onsite(0.3)
    hp = hn.copy()
    hp.add_pairing(delta=0.2, mode="px") # gap of the lead 0.395
    hn.setup_nambu_spinor()
    gpn = heterostructures.build(hp, hn).didv(energy=0.05)
    gnp = heterostructures.build(hn, hp).didv(energy=0.05)
    assert abs(gnp - 4.) < 1e-3 # two spin channels, Andreev reflected
    assert abs(gpn - gnp) < 1e-6


def test_a_normal_lead_with_rashba_is_normal_in_the_nambu_basis():
    """The slice of a 2D lead at fixed transverse momentum k has the hole
    block of the electron block at -k. With a term odd in k this was read
    as a pairing, so the slices of a normal lead counted as
    superconducting: didv of the 2D junction raised, and the slice alone
    went to the Keldysh formula. Without a pairing the conductance is the
    one of the same junction without the Nambu basis."""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(0.7)
    h.add_rashba(0.2)
    hn = h.copy()
    hn.turn_nambu()
    out = []
    for hi in (h, hn):
        ht = heterostructures.build(hi, hi)
        ht.set_coupling(0.5)
        ht.delta = 1e-4
        out.append((ht.didv(energy=0.15, imode="grid", nk=5),
                    ht.generate(0.2).didv(energy=0.15)))
    (plain, nambu) = out
    assert plain[0] > 0.5
    assert np.allclose(plain, nambu, atol=1e-8)
