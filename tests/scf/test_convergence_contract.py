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
from pyqula.multihopping import MultiHopping
from pyqula.scftk.convergence import (MeanFieldConvergenceError,
        require_converged)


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


def test_the_exact_engines_hold_the_charge_on_return():
    """the call of the guide, 19.2 electrons on the mesh, and a spinless
    density-density loop"""
    _holds(meanfield.VJinteraction(_square(), U=2., filling=0.15,
            mf="ferro", nk=8))
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    np.random.seed(1)
    _holds(meanfield.Vinteraction(h, V1=2., filling=0.3, nk=8))


def test_a_fixed_chemical_potential_has_no_charge_to_hold():
    scf = meanfield.VJinteraction(_square(), U=2., fermi=0.3, mf="ferro",
            nk=8)
    assert scf.converged and scf.charge0 is None
    assert scf.charge_residual is None


@pytest.mark.parametrize("filling,whole", [(0.15, False), (0.25, True)])
def test_zero_temperature_is_refused_and_a_temperature_holds_the_charge(
        filling, whole):
    """At T=0 the occupations are steps: 19.2 electrons on the 64 k-points
    are rounded, and 32 split a degenerate level of the mesh by the
    rounding of its energies. Both raise and ask for T>0"""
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


def test_the_methods_raise_with_the_scf_object():
    with pytest.raises(MeanFieldConvergenceError) as e:
        _square().get_mean_field_hamiltonian(U=2., filling=0.15,
                mf="ferro", nk=8, T=0.)
    assert e.value.scf.held_by == "zero_temperature"
    assert e.value.scf.charge_residual > 1e-3


def _island():
    return islands.get_geometry(name="honeycomb", n=3,
            nedges=6).get_hamiltonian(has_spin=True)


@pytest.mark.parametrize("tol", [1e-5, 1e-7])
def test_the_kpm_engines_hold_the_charge_in_total(tol):
    """read from the trace of the expansion, which the KPM density matrix
    holds for every orbital while it stores only the entries the
    interaction reads; 33.6 electrons on 84 states"""
    for scf in [meanfield.Vinteraction_kpm(_island(), U=2., filling=0.4,
                    mf="ferro", npol=200, tol=tol, verbose=0),
                meanfield.VJinteraction(_island(), U=2., filling=0.4,
                    mf="ferro", npol=200, tol=tol, integration="kpm")]:
        _holds(scf, measure="kpm")


@pytest.mark.parametrize("prec,held", [("single", "kpm_single"),
        ("double", "charge")])
def test_a_kpm_charge_that_stays_noisy_stops_the_loop(prec, held,
        monkeypatch):
    """The trace of the expansion in single precision is noise of about
    1e-8 per state, which at a few times 1e4 states is above tol on most
    iterations, so the field stops on a dip of the noise and the charge
    misses again after the extra step. Here a noise of 1e-3 on two of
    every three traces stands in for it: the loop gives up after
    KPM_CHARGE_PATIENCE such stops and names kpm_prec="double" in single
    precision. The floor itself is measured on the card
    (future_development/mean_field_survey.md)"""
    from pyqula.kpmtk import densitymatrix_kpm as D
    update, calls = D.LaggedFermi.update, [0]
    def noisy(self, h, trace):
        update(self, h, trace)
        calls[0] += 1
        if self.count is not None and calls[0] % 3:
            self.count += 1e-3
            self.error = abs(self.count - self.filling)
    monkeypatch.setattr(D.LaggedFermi, "update", noisy)
    with pytest.raises(MeanFieldConvergenceError) as e:
        meanfield.Vinteraction_kpm(_island(), U=2., filling=0.4,
                mf="ferro", npol=200, tol=1e-5, verbose=0, kpm_prec=prec)
    assert e.value.scf.held_by == held
    assert e.value.scf.iterations < 1000 # it gave up, not at maxiter
    assert ("kpm_prec=\"double\"" in str(e.value)) == (prec == "single")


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


def _split(eps):
    """the triangular lattice with the hopping along a1 scaled by 1+eps,
    which splits the level E=-2 of the mesh nk=8 into a shell of levels
    about eps apart (test_bdg_charge_coarse_mesh.py)"""
    h = geometry.triangular_lattice().get_hamiltonian()
    d = h.get_dict()
    for key in [(1, 0, 0), (-1, 0, 0)]: d[key] = d[key]*(1. + eps)
    h.set_multihopping(MultiHopping(d))
    h.turn_nambu()
    return h


def test_a_paired_shell_split_by_1e4_names_the_shell():
    """the step of the offset, 1.7e-5, is above tol, so the loop is not
    blind and drifts to maxiter: before it ended with the generic message
    of a slow loop, now with the shell that holds the charge"""
    np.random.seed(1)
    with pytest.raises(MeanFieldConvergenceError,
            match="a shell of levels") as e:
        _split(1e-4).get_mean_field_hamiltonian(U=-1.5, filling=0.2,
                mf="swave", nk=8, T=1e-7, maxiter=300)
    scf = e.value.scf
    assert scf.held_by == "paired" and scf.charge_residual > 1e-2
    assert "fermi=" in str(e.value)


def test_the_jax_engines_hold_the_charge():
    _holds(meanfield.VJinteraction(_square(), U=2., filling=0.15,
            mf="ferro", nk=8, use_jax=True))
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    np.random.seed(1)
    _holds(meanfield.Vinteraction(h, V1=1., filling=0.3, nk=8,
            use_jax=True))


def test_an_object_without_a_charge_gets_the_message_of_its_field():
    """the Kondo lattice loop records no charge: the message is the one
    of a loop that did not converge in its field"""
    class Stub: pass
    scf = Stub()
    scf.converged, scf.iterations, scf.residual, scf.tol = False, 7, 1e-3, 1e-5
    with pytest.raises(MeanFieldConvergenceError,
            match="did not converge in 7 iterations") as e:
        require_converged(scf)
    assert e.value.scf is scf


def test_the_exact_flake_that_stalls_ends_in_the_same_raise():
    """item 15 of open_items.md: the exact mean field on the 66-state flake
    (V1=1, mix=0.2) stalls, at 3.8e-4 per site at filling 0.25, while its
    density matrix holds 16.5 electrons exactly, so it ends in the raise
    of a loop held by its field"""
    flake = islands.get_geometry(name="honeycomb", n=2, nedges=3)
    guess = flake.get_hamiltonian()
    guess.add_sublattice_imbalance(0.2)
    with pytest.raises(MeanFieldConvergenceError,
            match="did not converge in 1000 iterations") as e:
        meanfield.Vinteraction(flake.get_hamiltonian(), V1=1.0, mf=guess,
                filling=0.25, tol=1e-5, mix=0.2, maxiter=1000)
    assert e.value.scf.held_by is None
    assert e.value.scf.charge_residual < 1e-9
