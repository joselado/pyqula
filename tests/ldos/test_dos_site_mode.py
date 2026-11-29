"""ldos.dos_site selects its method with mode=, in any case, and refuses an
unknown name. It used to return None for any name other than "ED" and
"KPM", including "kpm"."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import ldos


def _chain():
    """A finite chain of six sites"""
    g = geometry.chain().supercell(6)
    g.set_finite()
    return g.get_hamiltonian()


def test_unknown_mode_lists_the_accepted_ones():
    h = _chain()
    with pytest.raises(ValueError) as err:
        ldos.dos_site(h, mode="bogus")
    for name in ldos.dos_site_modes:
        assert repr(name) in str(err.value)


def test_mode_in_any_case():
    h = _chain()
    es = np.linspace(-1., 1., 11)
    (_, d1) = ldos.dos_site(h, mode="ed", energies=es, delta=0.1)
    (_, d2) = ldos.dos_site(h, mode="ED", energies=es, delta=0.1)
    assert np.allclose(d1, d2)
