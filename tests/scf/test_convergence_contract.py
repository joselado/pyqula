"""The convergence contract of the mean-field loops (scftk/convergence.py).

A loop is converged when its field changes by less than tol and the
density matrix it returns holds the requested charge to tol in total,
|N-N0| < tol electrons per unit cell, in every engine. A loop that cannot
reach both is not converged, records what held it in .held_by, and the
public entry points raise MeanFieldConvergenceError with a message that
names it and keeps the SCF object as .scf; check_convergence=False returns
that object instead. Decided on 1 December 2026
(future_development/mean_field_survey.md, "The convergence contract")."""
import numpy as np
import pytest

from pyqula import geometry, islands, meanfield
from pyqula.scftk.convergence import MeanFieldConvergenceError


def _square():
    np.random.seed(1)
    return geometry.square_lattice().get_hamiltonian()


def _holds(scf, measure="trace"):
    """converged, with the charge of the returned density matrix in tol"""
    assert scf.converged and scf.held_by is None
    assert scf.charge_measure == measure
    assert scf.charge_residual < scf.tol
    assert abs(np.trace(np.asarray(scf.dm[(0, 0, 0)])).real - scf.charge) \
            < 1e-10 or measure != "trace"


@pytest.mark.parametrize("filling,whole", [(0.15, False)])
def test_zero_temperature_is_refused_and_a_temperature_holds_the_charge(
        filling, whole):
    """At T=0 the occupations are steps: 19.2 electrons on the 64 k-points
    are rounded, which raises and asks for T>0"""
    for engine in (meanfield.VJinteraction, meanfield.Vinteraction):
        with pytest.raises(MeanFieldConvergenceError,
                match="at T=0") as e:
            engine(_square(), U=2., filling=filling, mf="ferro", nk=8, T=0.)
        assert "T>0" in str(e.value)
        assert ("not a whole number" in str(e.value)) == (not whole)
        scf = e.value.scf
        assert not scf.converged and scf.held_by == "zero_temperature"
        assert scf.residual < scf.tol # the field itself converged
        out = engine(_square(), U=2., filling=filling, mf="ferro", nk=8,
                T=0., check_convergence=False)
        assert not out.converged and out.held_by == "zero_temperature"
        _holds(engine(_square(), U=2., filling=filling, mf="ferro", nk=8,
                T=1e-7))


def _island():
    return islands.get_geometry(name="honeycomb", n=3,
            nedges=6).get_hamiltonian(has_spin=True)


@pytest.mark.parametrize("tol", [1e-7])
def test_the_kpm_engines_hold_the_charge_in_total(tol):
    """read from the trace of the expansion, which the KPM density matrix
    holds for every orbital while it stores only the entries the
    interaction reads; 33.6 electrons on 84 states"""
    for scf in [meanfield.Vinteraction_kpm(_island(), U=2., filling=0.4,
                    mf="ferro", npol=200, tol=tol, verbose=0),
                meanfield.VJinteraction(_island(), U=2., filling=0.4,
                    mf="ferro", npol=200, tol=tol, integration="kpm")]:
        _holds(scf, measure="kpm")


def _nambu_chain():
    h = geometry.chain().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_onsite(0.2)
    h.setup_nambu_spinor()
    return h


def test_the_kpm_loop_of_a_paired_state_at_a_filling_is_refused():
    """the KPM loop keeps the Fermi level of the normal state, so a paired
    state misses the charge (0.77 for 0.8); at a fixed chemical potential
    there is nothing to hold"""
    kw = dict(U=-2.5, V1=-0.8, nk=10, mf="swave", mix=0.5, npol=200,
            maxiter=500)
    with pytest.raises(MeanFieldConvergenceError,
            match="integration=\"ed\"") as e:
        meanfield.Vinteraction_kpm(_nambu_chain(), filling=0.4, **kw)
    assert e.value.scf.held_by == "kpm_nambu"
    assert e.value.scf.residual < 1e-5 # the field converged
    scf = meanfield.Vinteraction_kpm(_nambu_chain(), fermi=-0.5, **kw)
    assert scf.converged and scf.charge0 is None
