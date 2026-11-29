"""A pairing given as a callable mode sets its own symmetry and range, so a
keyword meant for a registered mode (nn=, a typo of delta) was swallowed and
the pairing built as if it had not been passed. It is refused now, as for a
registered mode."""
import numpy as np
import pytest

from pyqula import geometry


def _onsite_singlet(r1, r2):
    """s-wave singlet on each site, zero elsewhere"""
    if np.sum((r1-r2)**2) < 1e-6: return np.identity(2)  # the singlet, in the convention of the swave builder
    return np.zeros((2, 2))


@pytest.mark.parametrize("bad", [{"nn": 2}, {"detla": 0.3}])
def test_a_callable_mode_refuses_unknown_keywords(bad):
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(TypeError, match="callable mode"):
        h.add_pairing(mode=_onsite_singlet, delta=0.3, **bad)


def test_a_callable_mode_gives_the_registered_swave():
    """the accepted call still works, and the callable onsite singlet is the
    registered swave pairing"""
    h1 = geometry.chain().get_hamiltonian()
    h1.add_pairing(mode=_onsite_singlet, delta=0.3)
    h2 = geometry.chain().get_hamiltonian()
    h2.add_pairing(mode="swave", delta=0.3)
    e1 = np.sort(h1.get_bands(nk=20)[1])
    e2 = np.sort(h2.get_bands(nk=20)[1])
    assert np.allclose(e1, e2, atol=1e-10)
