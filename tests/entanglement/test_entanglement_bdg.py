"""Nambu/BdG entanglement. In the Nambu basis every orbital appears twice
(as a particle and as a hole), so the correlation matrix restricted to a
region has eigenvalues in (zeta,1-zeta) pairs and the entropy sum counts
every physical mode twice; entanglement.py divides it by two. These tests
pin that factor against the normal-state result of the very same
Hamiltonian at zero pairing, which is the only way to catch it: a wrong
factor would still produce a smooth, plausible-looking number."""

import pytest

from pyqula import geometry


def _normal_chain(has_spin=True):
    """Chain away from half filling, so no level sits at E=0"""
    h = geometry.chain().get_hamiltonian(has_spin=has_spin)
    h.add_onsite(0.3)
    return h


@pytest.mark.parametrize("has_spin,nspin", [(True, 1)])
def test_zero_pairing_bdg_reproduces_the_normal_state_entropy(has_spin, nspin):
    """Adding a Nambu doubling with zero pairing does not change the
    physical state, so the entanglement entropy must be unchanged. This
    checks both the factor 1/2 and the assumption that the Nambu
    components of a site are contiguous (a wrong orbital layout would
    scramble particle and hole blocks across the cut and break this).
    A Nambu Hamiltonian is always spinful, so one built from a spinless
    chain carries both spin species and twice its entropy."""
    h = _normal_chain(has_spin=has_spin)
    h_bdg = h.copy()
    h_bdg.add_swave(0.0)
    assert h_bdg.check_mode("spinful_nambu")
    for nsuper in [10, 14, 18]:
        s_normal = h.get_entanglement_entropy(nsuper=nsuper)
        s_bdg = h_bdg.get_entanglement_entropy(nsuper=nsuper)
        assert abs(s_bdg - nspin*s_normal) < 1e-9
