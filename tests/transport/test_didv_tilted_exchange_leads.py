import numpy as np
import pytest
import warnings

from pyqula import geometry, heterostructures, algebra
from pyqula.greentk import rg

# A chain with an exchange field of 0.5 has its two spin bands centred at
# +-0.5. With the field tilted away from z the two spin channels mix in
# the lead's own basis, and at exactly E=+-0.5 and delta=1e-12 (the
# broadening every S-matrix is evaluated at) the Sancho-Rubio decimation
# converged to the advanced solution for one of the two channels. That
# solution satisfies the Dyson equation just as well as the retarded one
# (residual ~1e-14), so the residual check accepted it, and the junction
# lost that channel's transmission: a conductance of 0.96 instead of 1.90
# at theta=0.6pi, and the same at 0.8pi and 0.9pi, only at those two
# energies and only for some angles. The rg module now also requires the
# answer to be retarded, see rg.causality_violation.

THETAS = [0.6*np.pi] # an angle that used to fail, as did 0.8pi and 0.9pi


def _lead(theta):
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0.5*np.sin(theta), 0., 0.5*np.cos(theta)])
    return h


def _junction(theta):
    h1 = geometry.chain().get_hamiltonian()
    h1.add_exchange([0., 0., 0.5])
    return heterostructures.create_leads_and_central(h1, _lead(theta), h1)


def _didv(ht, e):
    with warnings.catch_warnings(): # the broadening is raised there, and says so
        warnings.simplefilter("ignore")
        return ht.didv(energy=e)


@pytest.mark.parametrize("numba", [True])
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("energy", [0.5])
def test_surface_green_is_retarded_or_refused(theta, energy, numba):
    """At delta=1e-12 the decimation either returns a retarded surface
    Green's function or raises; it never returns the advanced one"""
    h = _lead(theta)
    intra = algebra.todense(h.intra)
    inter = algebra.todense(algebra.dagger(h.inter))
    try:
        gb, gs = rg.green_renormalization(intra, inter, energy=energy,
                                          delta=1e-12, numba=numba)
    except ValueError:
        return # refusing is allowed, a wrong answer is not
    assert rg.causality_violation(gs) < rg.dyson_tolerance
    assert rg.causality_violation(gb) < rg.dyson_tolerance


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("energy", [0.5])
def test_conductance_is_continuous_at_the_band_centre(theta, energy):
    """The conductance at exactly E=0.5 matches its value a hair away,
    instead of losing one of the two channels"""
    ht = _junction(theta)
    g0 = _didv(ht, energy)
    g1 = _didv(ht, energy*(1. - 1e-6))
    assert abs(g0 - g1) < 1e-3
    assert g0 > 1.5 # both channels conduct


@pytest.mark.parametrize("t", [2000., 5000., 1e4])
def test_both_channels_conduct_in_any_unit_of_energy(t):
    """A clean chain with a hopping t and an exchange field J of any
    direction has two open channels at E=J, so its conductance is 2, also
    with t in meV, where the Green's function is of order 1/t"""
    for J in ([.3, 0., .4], [.2, .1, .35], [.3, .3, .3], [.1, .25, .2]):
        h = geometry.chain().get_hamiltonian(tij=[t])
        h.add_exchange([x*t for x in J])
        ht = heterostructures.build(h, h)
        for s in (1., -1.):
            assert abs(_didv(ht, s*t*np.linalg.norm(J)) - 2.) < 1e-3
