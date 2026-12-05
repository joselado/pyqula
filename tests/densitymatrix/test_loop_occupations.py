"""The occupations of a loop, rebuilt from the filling it held.

A loop at a filling between two whole numbers of states holds the
fraction in a partly filled level. temperaturetk.occupations rebuilds
those occupations at the temperature of a reader. These tests use plain
arrays of eigenvalues: 12 levels with a doublet at the Fermi level, so
that the filling 0.3, 3.6 electrons, puts 0.6 electrons in a doublet with
3 levels below it.
"""
import numpy as np
import pytest
from scipy.special import expit

from pyqula.temperaturetk import occupations as O
from pyqula.spectrum import get_fermi_energy_T
from pyqula.densitymatrix import nonzero_smearing

LEVELS = np.array([-1.0, -0.7, -0.3, 0.0, 0.0, 0.2, 0.5, 0.6, 0.8, 1.0,
    1.1, 1.3])
FILLING = 0.3


def loop_levels(T_loop):
    """The levels measured from the Fermi level a loop at T_loop holds
    3.6 electrons with"""
    if T_loop==0.: return LEVELS.copy()
    mu = get_fermi_energy_T(LEVELS, FILLING, T=T_loop, fractional=True)
    return LEVELS - mu


def count(ref, es, T):
    return np.sum(ref.occupations(es))


@pytest.mark.parametrize("T_loop", [0.])
def test_step_fills_the_level_at_the_cut_in_part(T_loop):
    """At T=0 the closed form: the multiplet at the cut, with g states and
    N_below states under it, holds (N-N_below)/g, every level below it is
    full and every level above empty"""
    es = loop_levels(T_loop)
    ref = O.build_occupations(es, FILLING, T_loop=T_loop, T=0.)
    assert ref is not None and ref.partial
    theta = (12*FILLING - 3)/2. # 0.3
    occ = ref.occupations(es)
    assert np.allclose(occ[:3], 1., atol=1e-14)
    assert np.allclose(occ[3:5], theta, atol=1e-14)
    assert np.allclose(occ[5:], 0., atol=1e-14)
    # a kernel at the smearing of a step turns the energies into theta
    e = ref.energies(es, smearing=nonzero_smearing(0.))
    assert np.allclose(expit(-e[3:5]/1e-15), theta, atol=1e-14)


@pytest.mark.parametrize("T_loop", [1e-3])
@pytest.mark.parametrize("T", [1e-7])
def test_count_holds_the_charge_at_any_temperature(T_loop, T):
    """At T>0 the Fermi level holds the charge of the loop, to the
    rounding of the count, also for a reader temperature below the one of
    the loop"""
    es = loop_levels(T_loop)
    ref = O.build_occupations(es, FILLING, T_loop=T_loop, T=T)
    assert ref is not None
    assert abs(count(ref, es, T) - 12*FILLING) < 1e-12*12*FILLING


@pytest.mark.parametrize("T", [1e-7])
def test_a_split_doublet_gets_one_occupation(T):
    """A doublet split by the rounding, 1e-15, is one multiplet: its two
    states get the same occupation, which a Fermi-Dirac weight at T=1e-7
    would split by 1e-15/(4T)"""
    es = LEVELS.copy()
    es[4] += 1e-15
    ref = O.build_occupations(es, FILLING, T_loop=0., T=T)
    occ = ref.occupations(es)
    assert occ[3] == occ[4]
    assert abs(np.sum(occ) - 12*FILLING) < 1e-12
    # the energies a reader diagonalizes again, split another way
    es2 = LEVELS.copy()
    es2[3] -= 7e-16
    assert np.array_equal(ref.occupations(es2), occ)
