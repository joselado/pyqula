"""The conductance of a normal-superconductor junction does not depend on
which side the superconductor is.

didv_BdG takes the Andreev reflection of the normal lead. The normal lead
was chosen from the onsite pairing of the left lead alone, so a p-wave
lead, whose pairing lives on the bonds, was taken as the normal one when
it was on the left. The oracle is the mirror symmetry of the two-terminal
junction, and the BTK limit of a transparent contact inside the gap, two
per channel."""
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
