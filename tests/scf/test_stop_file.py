"""A file named STOP in the working directory stops a density-density
mean-field loop by hand. A loop stopped by hand has not converged: it
returns its current iterate with converged=False, and the public entry
points raise MeanFieldConvergenceError, as for a loop that reaches maxiter.
Before, the STOP file put the incoming guess back as the output of the
iteration, so the loop saw no change and reported convergence."""
import os

import numpy as np
import pytest

from pyqula import geometry, meanfield
from pyqula.meanfield import MeanFieldConvergenceError
from pyqula.scftk import densitydensity, densitydensity_kpm


def _write_stop_at(ndm):
    """A callback_dm that creates the STOP file on the ndm-th density
    matrix, while the loop runs (the loop removes an older one at start)"""
    count = [0]
    def callback(dm):
        count[0] += 1
        if count[0] == ndm: open("STOP", "w").close()
        return dm
    return callback


def _honeycomb():
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)


@pytest.mark.parametrize("solver", ["plain", "anderson", "broyden_mixing"])
def test_a_stopped_loop_is_not_converged(solver):
    """The antiferromagnet at U=3 needs about 200 iterations to reach
    tol=1e-10, so a stop after three density matrices is far from it"""
    np.random.seed(0)
    scf = densitydensity.Vinteraction(_honeycomb(), U=3.0, filling=0.5,
            nk=6, mf="antiferro", tol=1e-10, write=False, solver=solver,
            callback_dm=_write_stop_at(3))
    assert not scf.converged
    assert scf.residual > 1e-10 # the error the loop had reached
    # the current iterate, not the guess: its density matrix gives back
    # the mean field it reports for the next step
    mf = densitydensity.get_mf(scf.v, scf.dm)
    assert all(np.max(np.abs(mf[d]-scf.mf[d])) < 1e-12 for d in mf)


def test_the_public_entry_point_raises_on_a_stopped_loop():
    np.random.seed(0)
    with pytest.raises(MeanFieldConvergenceError, match="did not converge"):
        meanfield.Vinteraction(_honeycomb(), U=3.0, filling=0.5, nk=6,
                mf="antiferro", tol=1e-10, write=False,
                callback_dm=_write_stop_at(3))


def test_a_stop_file_left_before_the_call_is_removed():
    """A STOP file that is already there when the loop starts is removed,
    so it does not stop the loop, which then converges"""
    open("STOP", "w").close()
    np.random.seed(0)
    scf = densitydensity.Vinteraction(_honeycomb(), U=1.0, filling=0.5,
            nk=4, mf="antiferro", tol=1e-6, write=False)
    assert scf.converged
    assert not os.path.exists("STOP")


def test_a_stopped_kpm_loop_is_not_converged():
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
            has_spin=True)
    np.random.seed(0)
    scf = densitydensity_kpm.Vinteraction_kpm(h, U=3.0, filling=0.5, nk=2,
            npol=60, mf="antiferro", tol=1e-10, write=False, verbose=0,
            callback_dm=_write_stop_at(3))
    assert not scf.converged
    assert scf.iterations == 2 and scf.residual > 1e-10
