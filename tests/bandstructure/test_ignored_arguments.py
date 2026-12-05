"""Four arguments that were accepted at the signature, and then dropped
before the code that was supposed to read them -- the failure mode no
unknown-keyword check can catch, because the name is a real parameter.

check.py, vev.py and specialhamiltonian.py have no topic directory of
their own in tests/, so their regression checks live here next to
bandstructure.lowest_bands rather than in a directory this change does
not otherwise touch.
"""

import numpy as np
import pytest

from pyqula import geometry, specialhamiltonian


def _island(n=4):
    g = geometry.chain().supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_exchange([0.3, 0.5, 0.2])
    return h


def test_check_raises_on_broken_electron_hole_symmetry():
    """The electron-hole branch printed a message and called exit(),
    terminating the caller's interpreter with status 0 instead of raising
    something that can be caught, logged or reported."""
    h = _island(2)
    h.setup_nambu_spinor()
    n = h.intra.shape[0]
    # a chemical potential added to the WHOLE Nambu space, electrons and
    # holes alike, which is precisely what breaks electron-hole symmetry
    h.intra = np.array(h.intra) + 0.3*np.identity(n)
    with pytest.raises(ValueError):
        h.check()


def test_soc_tmdc_honours_soc():
    """SOC_TMDC built its phase with a literal phi=.5 whatever soc was, so
    SOC_TMDC(soc=0.0) and SOC_TMDC(soc=0.9) were bit-identical -- and the
    default of 0.0 reads as 'no SOC', which is not what it gave. soc is
    the strength here (its internal caller TMDC_MX2 has always multiplied
    the result by it), so the Hamiltonian must be linear in it."""
    unit = specialhamiltonian.SOC_TMDC()
    half = specialhamiltonian.SOC_TMDC(soc=0.5)
    off = specialhamiltonian.SOC_TMDC(soc=0.0)
    from pyqula import algebra
    def mats(h):
        return [algebra.todense(h.intra)] + [algebra.todense(t.m)
                                                for t in h.hopping]
    for (mu, mh, mo) in zip(mats(unit), mats(half), mats(off)):
        assert np.max(np.abs(mh - 0.5*mu)) < 1e-12
        assert np.max(np.abs(mo)) < 1e-12
    # the unit SOC is not zero (it lives in the intercell hoppings)
    assert max([np.max(np.abs(m)) for m in mats(unit)]) > 1e-6
