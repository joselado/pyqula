"""The string options of the BSE (solver=, screening=, channel=, gauge=,
method=, particle=, metric=) are read in any case, through
keywords.canonical, and an unknown one raises a ValueError that lists
every accepted name, read from the one registry the dispatch uses.

The case is checked end to end and not only on the check itself, because
several of these options were compared before their check ran: a
"CRPA" screening lost its band window, and an "Iterative" solver with n=
returned the default number of excitons."""
import numpy as np
import pytest

from testutils import gapped_ionic_chain, gapped_honeycomb
from pyqula.bsetk import solve, screening, gauge, spectral, topology
from pyqula.bsetk.interaction import density_interaction

NK = 6


def _chain():
    h = gapped_ionic_chain()
    return h, density_interaction(h, U=1.0, V1=0.5)


def _nondegenerate_chain():
    """A spinless chain with four different onsite energies, so that
    nv=nc=1 is a genuine window for cRPA (see test_bse_screening.py)"""
    from pyqula import geometry
    onsite = [1.3, -0.9, 0.6, -1.1]
    h = geometry.chain().supercell(4).get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: onsite[int(round(r[0] - 0.5)) % 4])
    return h.get_multicell().get_dense()


def _assert_lists(err, names):
    message = str(err.value)
    for n in names: assert repr(n) in message, (n, message)


def test_an_unknown_solver_lists_every_solver():
    h, W = _chain()
    with pytest.raises(ValueError, match="solver must be one of") as err:
        h.get_bse(V=W, nk=NK, tda=True, solver="lanczos")
    _assert_lists(err, solve.get_solver_names())
    assert solve.get_solver_names() == ["dense", "iterative", "qtt"]


def test_an_unknown_screening_lists_every_screening():
    h, W = _chain()
    with pytest.raises(ValueError, match="screening must be one of") as err:
        h.get_bse(V=W, nk=NK, screening="gw")
    _assert_lists(err, screening.get_screening_names())
    with pytest.raises(ValueError, match="screening must be one of") as err:
        h.get_screened_interaction(V=W, nk=NK, screening="gw")
    _assert_lists(err, screening.get_screening_names())


def test_an_unknown_screening_channel_lists_every_channel():
    h, W = _chain()
    with pytest.raises(ValueError, match="channel must be one of") as err:
        h.get_screened_interaction(V=W, nk=NK, channel="spin")
    _assert_lists(err, screening.get_channel_names())


def test_an_unknown_gauge_of_the_bse_lists_auto_too():
    h, W = _chain()
    with pytest.raises(ValueError, match="gauge must be one of") as err:
        h.get_bse(V=W, nk=NK, gauge="smooth")
    _assert_lists(err, gauge.get_gauge_names()+["auto"])


def test_an_unknown_method_or_particle_of_the_exciton_map():
    h, W = _chain()
    with pytest.raises(ValueError, match="method must be one of") as err:
        h.get_exciton_structure_factor(V=W, nk=NK, method="exact")
    _assert_lists(err, sorted(spectral._methods))
    with pytest.raises(ValueError, match="particle must be one of") as err:
        h.get_exciton_kdos_bands(V=W, nk=NK, particle="positron")
    _assert_lists(err, sorted(spectral._particles))


def test_an_unknown_metric_lists_every_metric():
    with pytest.raises(ValueError, match="metric must be") as err:
        topology._check_metric("minkowski")
    _assert_lists(err, topology.get_metric_names())


def test_the_solver_in_any_case():
    h, W = _chain()
    e0 = h.get_bse(V=W, nk=NK, tda=True, solver="iterative").energies
    e1 = h.get_bse(V=W, nk=NK, tda=True, solver="Iterative").energies
    assert np.allclose(e0, e1, atol=1e-10)
    b = h.get_bse(V=W, nk=NK, tda=True, solver="DENSE")
    assert b.solver == "dense"


def test_exciton_bands_with_the_solver_in_another_case():
    """n sets neig of the iterative solver, which needs the solver read in
    any case before the BSE itself is built"""
    h, W = _chain()
    path = [[0., 0., 0.], [0.25, 0., 0.]]
    qs, es = h.get_exciton_bands(V=W, nk=16, tda=True, solver="ITERATIVE",
                                 qpath=path, n=6)
    assert len(es) == 6*len(path)


def test_crpa_in_any_case_keeps_its_band_window():
    h = _nondegenerate_chain() # spinless, so no U
    V = density_interaction(h, V1=0.5, V2=0.2)
    a = h.get_bse(V=V, nk=NK, nv=1, nc=1, screening="crpa")
    b = h.get_bse(V=V, nk=NK, nv=1, nc=1, screening="CRPA")
    assert b.screening == "crpa"
    assert np.allclose(a.energies, b.energies, atol=1e-10)
    assert abs(a.W.epsmin - b.W.epsmin) < 1e-12


def test_the_screening_channel_in_any_case():
    h = gapped_honeycomb(mass=1.0)
    V = density_interaction(h, U=1.0, V1=0.4)
    a = h.get_bse(V=V, nk=4, screening="rpa", channel="orbital")
    b = h.get_bse(V=V, nk=4, screening="Rpa", channel="Orbital")
    assert np.allclose(a.energies, b.energies, atol=1e-10)
    W = h.get_screened_interaction(V=V, nk=4, channel="CHARGE")
    assert W.channel == "charge"


def test_the_gauge_in_any_case():
    h, W = _chain()
    e0 = h.get_bse(V=W, nk=NK, gauge="phase").energies
    e1 = h.get_bse(V=W, nk=NK, gauge="Phase").energies
    e2 = h.get_bse(V=W, nk=NK, gauge="AUTO").energies
    assert np.allclose(e0, e1, atol=1e-10)
    assert np.allclose(e0, e2, atol=1e-8)
    assert gauge.check_gauge("Auto", auto=True) == "auto"


def test_the_method_and_particle_of_the_exciton_map_in_any_case():
    h, W = _chain()
    kw = dict(V=W, nk=NK, qpath=[[0., 0., 0.]], energies=np.linspace(0., 4., 20),
              delta=0.2)
    a = h.get_exciton_kdos_bands(method="dense", particle="hole",
                                 operator="Sz", **kw)[2]
    b = h.get_exciton_kdos_bands(method="Dense", particle="HOLE",
                                 operator="Sz", **kw)[2]
    assert np.allclose(a, b, atol=1e-12)


def test_the_exciton_chern_solver_and_metric_in_any_case():
    """solver="Dense" used to reach the refusal of the other two solvers
    as a NotImplementedError"""
    from pyqula.bsetk.topology import mode_states
    h = gapped_honeycomb(spinful=False)
    V = density_interaction(h, V1=0.6)
    a = mode_states(h, "exciton", V=V, nk=4, tda=True)
    b = mode_states(h, "exciton", V=V, nk=4, tda=True, solver="Dense")
    assert np.allclose(a, b, atol=1e-10) # the same solve, the same states
    assert topology._check_metric("Casida") == "casida"


def _spinless_chain():
    """The gapped two-band chain of test_bse_qtt.py"""
    from pyqula import geometry
    h = geometry.chain().supercell(2).get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.9 * (-1) ** int(round(r[0] - 0.5)))
    return h.get_multicell().get_dense()


def test_an_unknown_unfolding_of_the_quantics_solver():
    from pyqula.bsetk import qtt
    h = _spinless_chain()
    V = density_interaction(h, V1=0.8)
    with pytest.raises(ValueError, match="unfolding must be one of") as err:
        h.get_bse(V=V, nk=8, tda=True, solver="qtt", unfolding="fused")
    _assert_lists(err, qtt.get_unfolding_names())


def test_the_unfolding_and_the_solver_of_the_quantics_solver_in_any_case():
    h = _spinless_chain()
    V = density_interaction(h, V1=0.8)
    kw = dict(V=V, nk=8, tda=True, tolerance=1e-10, coarse_nk=8)
    a = h.get_bse(solver="qtt", unfolding="interleaved", **kw)
    b = h.get_bse(solver="QTT", unfolding="Interleaved", **kw)
    assert abs(a.get_energies()[0] - b.get_energies()[0]) < 1e-12
