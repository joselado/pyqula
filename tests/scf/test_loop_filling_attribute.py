"""A converged normal-state mean field carries the filling it held.

h.filling and h.filling_nk are what the readouts rebuild the occupations
of the loop from (temperaturetk.occupations). Every normal-state loop at
a filling sets them, a loop at a fixed Fermi level does not, the
operations that keep the state keep them, and a Hamiltonian changed after
its loop is read as before, since zero energy no longer holds the charge.
"""
import numpy as np
import pytest
from scipy.special import expit

from pyqula import geometry, islands, meanfield
from pyqula.temperaturetk.occupations import loop_occupations
from pyqula.filling import eigenvalues

FILLING = 0.3 # 3.6 of the 12 states of the island


def _island():
    """6-site honeycomb island with a weak generic exchange, so that the
    loop at filling 0.3 puts 0.6 electrons in a doublet"""
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)
    h = g.get_hamiltonian()
    v = np.random.default_rng(0).random(3) - 0.5 # a generic direction
    v = v/np.sqrt(v.dot(v))
    h.add_exchange(1e-2*v)
    mf = h.copy(); mf.add_exchange(0.5*v)
    return h, mf


def _engine(name, **kw):
    h, mf = _island()
    # the tolerance does not matter for the attribute; the normal loop of
    # this island stalls near 2e-5 per site with Vinteraction
    common = dict(filling=FILLING, nk=1, tol=1e-4, verbose=0)
    common.update(kw)
    if name=="densitydensity":
        return meanfield.Vinteraction(h, U=3.0, mf=mf, T=1e-7,
                maxiter=3000, **common)
    if name=="densitydensity_jax":
        pytest.importorskip("jax")
        return meanfield.Vinteraction(h, U=3.0, mf=mf, T=1e-5,
                use_jax=True, **common)
    if name=="spinspin":
        return meanfield.VJinteraction(h, U=3.0, J1=0.1, mf=mf, T=1e-7,
                maxiter=3000, **common)
    if name=="vjinteraction_jax":
        pytest.importorskip("jax")
        return meanfield.VJinteraction(h, U=3.0, J1=0.1, mf=mf, T=1e-5,
                use_jax=True, **common)
    if name=="kpm": # the KPM route of the exchange loop
        common["tol"] = 1e-4 # above the floor of the Chebyshev expansion
        return meanfield.VJinteraction(h, U=3.0, mf=mf, T=1e-3,
                integration="kpm", maxiter=300, **common)
    if name=="densitydensity_kpm":
        from pyqula.scftk.densitydensity_kpm import Vinteraction_kpm
        common["tol"] = 1e-4
        return Vinteraction_kpm(h, U=3.0, mf=mf, T=1e-3, maxiter=300,
                **common)
    raise ValueError(name)


def _converged_island():
    """The island converged to 1e-8 by the engine of
    get_mean_field_hamiltonian, as in the measurements of the design"""
    h, mf = _island()
    return h.get_mean_field_hamiltonian(U=3.0, filling=FILLING, mf=mf,
            tol=1e-8, T=1e-7)


ENGINES = ["densitydensity", "densitydensity_jax", "spinspin",
        "vjinteraction_jax", "kpm", "densitydensity_kpm"]


@pytest.mark.parametrize("name", ENGINES)
def test_each_loop_keeps_its_filling(name):
    h = _engine(name).hamiltonian
    assert h.filling==FILLING
    assert h.filling_nk==1


@pytest.mark.parametrize("name", ["densitydensity", "spinspin"])
def test_a_fixed_fermi_level_keeps_no_filling(name):
    h, mf = _island()
    kw = dict(fermi=0.1, nk=1, tol=1e-6, verbose=0, mf=mf)
    if name=="densitydensity":
        scf = meanfield.Vinteraction(h, U=3.0, **kw)
    else: scf = meanfield.VJinteraction(h, U=3.0, J1=0.1, **kw)
    assert scf.hamiltonian.filling is None
    assert scf.hamiltonian.filling_nk is None


def test_a_loop_forgets_the_filling_of_its_start():
    """A converged h given to a loop at a fixed Fermi level does not pass
    its filling on"""
    h = _engine("densitydensity").hamiltonian
    assert h.filling==FILLING
    mf = _island()[1]
    scf = meanfield.Vinteraction(h, U=3.0, fermi=0.1, nk=1, tol=1e-6,
            verbose=0, mf=mf)
    assert scf.hamiltonian.filling is None


def _chain_state():
    """A chain at a filling, whose loop keeps the filling and the mesh"""
    g = geometry.chain()
    h = g.get_hamiltonian()
    h.add_exchange([0., 0., 0.2])
    return meanfield.Vinteraction(h, U=2.0, filling=0.3, nk=20, mf="ferro",
            tol=1e-7, verbose=0).hamiltonian


def test_the_operations_that_keep_the_state_keep_the_filling():
    h = _chain_state()
    assert h.filling==0.3 and h.filling_nk==20
    c = h.copy()
    r = h.copy(); r.global_spin_rotation(vector=[0., 1., 0.], angle=0.4)
    s = h.get_supercell(2)
    m = h*1.0
    for x in (c, r, s, m):
        assert x.filling==0.3 and x.filling_nk==20


def test_the_island_has_a_partly_filled_level():
    """The reason for the attribute: the loop at filling 0.3 holds 3.6
    electrons in a partly filled level"""
    h = _converged_island()
    ref = loop_occupations(h)
    assert ref is not None and ref.partial


@pytest.mark.parametrize("change", ["shift", "onsite"])
def test_a_changed_hamiltonian_is_read_as_before(change):
    """After shift_fermi or add_onsite zero no longer holds the charge, so
    there is no reference, and get_filling counts the Fermi-Dirac weight
    at zero energy, as it did before the attribute"""
    h = _converged_island()
    if change=="shift": h.shift_fermi(0.2)
    else: h.add_onsite(np.linspace(-0.3, 0.3, len(h.geometry.r)))
    assert loop_occupations(h) is None
    es = eigenvalues(h, nk=1)
    count = np.sum(expit(-es/h.temperature))/len(es)
    assert abs(h.get_filling(nk=1) - count) < 1e-14
