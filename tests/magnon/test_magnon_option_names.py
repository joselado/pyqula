"""The string options of the magnons (channel= of the spin-flip BSE, by=
of its bands, method= of get_magnon_bands, convention= of the thermal
Hall conductivity) are read in any case, through keywords.canonical, and
an unknown one raises a ValueError that lists every accepted name, read
from the one registry the dispatch uses."""
import functools
import numpy as np
import pytest

from pyqula import geometry
from pyqula import hamiltonians
from pyqula.bsetk import spinflip, thermalhall

NK = 6
QPATH = [[0., 0., 0.], [0.2, 0., 0.]]


@functools.lru_cache(maxsize=None)
def _ferromagnet():
    """The saturated Hubbard chain of test_goldstone.py"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 3.0])
    return h.get_mean_field_hamiltonian(U=10.0, filling=0.5, mf=mf, nk=NK,
                                        tol=1e-10)


def _assert_lists(err, names):
    message = str(err.value)
    for n in names: assert repr(n) in message, (n, message)


def test_an_unknown_channel_lists_every_channel():
    h = geometry.chain().get_hamiltonian() # refused before any work
    with pytest.raises(ValueError, match="channel must be one of") as err:
        h.get_magnon_energies(nk=NK, channel="sz")
    _assert_lists(err, spinflip.get_channel_names())


def test_an_unknown_by_lists_every_ordering():
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="by must be one of") as err:
        h.get_magnon_bands(method="tdhf", by="frequency", qpath=QPATH)
    _assert_lists(err, spinflip.get_by_names())


def test_an_unknown_method_lists_every_method():
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="method must be one of") as err:
        h.get_magnon_bands(method="lswt")
    _assert_lists(err, hamiltonians.get_magnon_band_methods())
    assert hamiltonians.get_magnon_band_methods() == ["pair", "rpa", "tdhf"]


def test_an_unknown_convention_lists_every_convention():
    with pytest.raises(ValueError, match="accepted ones") as err:
        thermalhall._check_convention("middle")
    _assert_lists(err, thermalhall.get_convention_names())
    assert thermalhall._check_convention("Center") == "center"


def test_the_channel_in_any_case():
    h = _ferromagnet()
    q = [0.25, 0., 0.]
    a = h.get_magnon_energies(nk=NK, q=q, channel="all")
    b = h.get_magnon_energies(nk=NK, q=q, channel="ALL")
    assert np.allclose(a, b, atol=1e-12)
    c = h.get_magnon_energies(nk=NK, q=q, channel="Acoustic")
    d = h.get_magnon_energies(nk=NK, q=q, channel="acoustic")
    assert np.allclose(c, d, atol=1e-12)


@pytest.mark.parametrize("old", ["auto", "spinflip", "SpinFlip"])
def test_the_old_channel_names_are_refused_with_the_new_ones(old):
    """channel= took "auto", "spinflip" and "all" before 1 December 2026,
    when it became the spin-flip channel; the two old names say what
    replaces them and list the accepted ones, before any work"""
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="acoustic") as err:
        h.get_magnon_energies(nk=NK, channel=old)
    _assert_lists(err, spinflip.get_channel_names())
    assert spinflip.get_channel_names() == ["acoustic", "all", "both",
                                            "exchange"]


@pytest.mark.parametrize("old", ["auto", "spinflip"])
def test_the_pair_route_refuses_the_old_channel_names_too(old):
    """The pair-basis ladder (method="pair") reads channel= from the same
    registry as the TDHF magnons, so it refuses the old names with the
    same message, before any work"""
    from pyqula.chitk import pairchi
    h = geometry.chain().get_hamiltonian()
    for call in (lambda: h.get_magnon_bands(method="pair", channel=old),
                 lambda: pairchi.pair_rpa_poles(h, channel=old)):
        with pytest.raises(ValueError, match="acoustic") as err:
            call()
        _assert_lists(err, spinflip.get_channel_names())
    with pytest.raises(ValueError, match="channel must be one of"):
        pairchi.pair_rpa_poles(h, channel="sz")


def test_the_method_and_by_of_the_bands_in_any_case():
    h = _ferromagnet()
    kw = dict(nk=NK, qpath=QPATH, n=1)
    qs, a = h.get_magnon_bands(method="tdhf", by="weight", **kw)
    qs, b = h.get_magnon_bands(method="TDHF", by="Weight", **kw)
    assert np.allclose(a, b, atol=1e-12)


def test_a_spinon_hamiltonian_refuses_the_pair_ladder_in_any_case():
    """A bond-decoupled spinon mean field refuses method="pair" and
    "tdhf" by name, so the name has to be folded before that refusal and
    not only after it, where the ladder would run"""
    from pyqula import spinon
    h = geometry.chain().get_hamiltonian()
    s = spinon.SpinonHamiltonian.__new__(spinon.SpinonHamiltonian)
    s.__dict__.update(h.__dict__)
    s.site_spin_vertex = True # as after decoupling="bond"
    for method in ("TDHF", "Pair"):
        with pytest.raises(NotImplementedError, match="decoupling='bond'"):
            s.get_magnon_bands(method=method)
