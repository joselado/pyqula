import numpy as np
import pytest

from pyqula import islands
from testutils import assert_all_consistent, SCF_MAXERROR

ENERGIES = np.linspace(-0.4, 0.4, 21)


def _converged_island(filling=1./3., seed=None):
    """A small zigzag-edged honeycomb island, converged from an explicit
    initial guess -- a copy of the bare Hamiltonian with an exchange field
    along a random direction v -- rather than the SCF's own mf="random"
    mode, which was found to converge erratically (occasionally very
    slowly) for this geometry. A tiny persistent seed field along the same
    direction v is also added to h itself: without any field on h, this
    system's self-consistent solution is the trivial (unmagnetized)
    paramagnetic one regardless of the initial guess, so the seed is what
    actually selects a magnetically ordered solution, along a definite
    (here: random, not fixed) direction.

    filling=1/3 (not the more obvious 0.5, half-filling) is deliberate:
    at exactly half-filling this system's density-density SCF never
    generates any interaction-driven magnetic correction at all (verified
    directly -- the converged Hamiltonian differs from the seeded input by
    less than 1e-13 regardless of U or seed strength), so the converged
    magnetization there is just the input seed field passed through
    unchanged, and a same-direction check wouldn't actually exercise the
    SCF. At filling=1/3 the SCF does contribute substantially (the
    converged Hamiltonian differs from the seeded input by order 1), so
    checking its direction against v is a genuine test of self-consistent
    convergence, not just of the seed surviving unchanged.

    1/3 is 4 of the 12 states, a whole number of electrons, and the
    converged state is an insulator with a gap of 1.0. This is the state
    the test was written on: it used filling=0.3, which the loop rounded
    to 4 electrons until the normal-state mean field held a fractional
    charge (17743041). At 0.3 it now holds 3.6 electrons, a doublet at
    the Fermi level filled to 0.8, and the occupation of that level moves
    by the rounding of H over the loop temperature T=1e-7: shifting the
    converged h by 1e-15 times the identity changes the summed dressed
    trace by 5e-6, above the 1e-6 bound of the test below, while at 4
    electrons the rotation changes it by 1e-11. The filling=0.3 state has
    its own test, test_dressed_spinchi_full_on_a_partly_filled_level, with
    a bound set by that rounding.

    seed fixes the random direction v; None draws it from the global
    numpy generator.

    Returns the converged Hamiltonian together with v, so callers can
    check the converged magnetization direction matches the seed/initial-
    guess direction."""
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)  # 6 sites
    h = g.get_hamiltonian()
    rng = np.random if seed is None else np.random.default_rng(seed)
    v = rng.random(3) - .5  # random exchange direction
    v = v / np.sqrt(v.dot(v))  # normalize
    h.add_exchange(1e-2*v)
    mf = h.copy()
    mf.add_exchange(0.5*v)  # initial guess
    hmf = h.get_mean_field_hamiltonian(U=3.0, filling=filling, mf=mf,
                                        tol=SCF_MAXERROR)
    return hmf, v


def _trace_imag(h, **kwargs):
    es, chis = h.get_spinchi_full(energies=ENERGIES, delta=1e-2, **kwargs)
    return np.array([np.trace(c).imag for c in chis])


@pytest.mark.slow
@pytest.mark.parametrize("RPA", [True])
def test_spinchi_full_is_rotationally_symmetric(RPA):
    """Tr[Im chi(w)] must be the same for a mean-field solution and for
    that exact same solution after a global spin rotation: get_spinchi_full
    sums over Sx, Sy, Sz, a rotationally-invariant combination, so a global
    spin rotation of the converged Hamiltonian must not change the result."""
    h, v = _converged_island()

    # the SCF must actually converge to a solution magnetized along the
    # seed/initial-guess direction v, not some unrelated (or zero) direction.
    # The threshold (1.0) is well above the ~0.06 that the persistent seed
    # field alone would give with no interaction-driven contribution at all
    # (and well below the ~3.0 actually converged to here), so this also
    # catches a regression where the SCF stops contributing anything.
    # mode="field": the threshold below is calibrated on the mean-field
    # exchange term (the order parameter of the SCF loop), which is what
    # "the SCF stopped contributing" would show up in. The default,
    # mode="vev", is the induced moment and has a different scale.
    mtot = h.get_magnetization(mode="field").sum(axis=0)
    assert np.linalg.norm(mtot) > 1.0, "converged to a non-magnetic solution"
    assert abs(np.dot(mtot/np.linalg.norm(mtot), v) - 1.) < 1e-3

    # a single-axis rotation (z -> x) and a generic compound rotation
    h_axis = h.copy()
    h_axis.global_spin_rotation(vector=[0., 1., 0.], angle=0.5)
    h_generic = h.copy()
    h_generic.global_spin_rotation(vector=[0., 0., 1.], angle=0.17)
    h_generic.global_spin_rotation(vector=[0., 1., 0.], angle=0.31)
    h_generic.global_spin_rotation(vector=[1., 0., 0.], angle=0.08)

    outs = [_trace_imag(hi, RPA=RPA) for hi in (h, h_axis, h_generic)]
    assert_all_consistent(outs, 1e-6, "spinchi_full trace under spin rotation")


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0])
def test_dressed_spinchi_full_on_a_partly_filled_level(seed):
    """The rotation check of the dressed response at filling 0.3, where the
    loop holds 3.6 electrons and leaves a doublet at the Fermi level filled
    to 0.8 each, read at the default temperature, the one of the loop.

    The occupation 0.8 is stored in H as an energy offset of T*ln(4) from
    the Fermi level, so when the response recomputed the occupations from
    the energies, a rounding of H of order eps moved the occupation of the
    level by about eps/T, 1e-9 at T=1e-7. The response reads the
    occupations of the loop (temperaturetk.occupations), the levels
    snapped to the multiplets of the loop and the Fermi level solved on
    the charge: the bare bubble then moves by 1e-15 relative under the two
    rotations and the shifts by 1e-15 and by 1e-13.

    The level at the Fermi energy gives the bare bubble a Curie term
    f(1-f)/T, 1.6e6 at T=1e-7. The dressed response of the package is the
    one at a fixed chemical potential, and this test asserts that
    convention. At fixed chemical potential the number of electrons of
    the doublet is free to fluctuate, and the interaction does not screen
    that fluctuation: the dressed dN/dmu is 3199545 where the bare one is
    3200000. So half of the Curie term stays in the dressed spin response:
    the summed trace is 190636, where the bare one is 381062. The ladder
    of the pair basis, an independent sum of the same series, gives the
    same number, to 8e-7 to 1.1e-5 for seeds 0 to 3. A second read
    confirmed it as the derivative of the Hartree-Fock equations at fixed
    chemical potential with its own root finder, at T=1e-2 and 1e-3, to
    2.5e-7. The package loop cannot check it, because the state is a
    saddle of the functional at fixed chemical potential (the smallest
    eigenvalue of the static kernel is -515 at T=1e-7), and a loop in a
    field does not come back to it.

    This is not the response of the state that the loop made. The loop of
    this island held the filling, and with the number of electrons held
    the response is chi_ab - chi_an chi_nb/chi_nn of the same four
    channels. That projection removes the number fluctuation and the
    Curie term with it: the summed trace is 106.42, with no growth as
    1/T. The entry points do not apply the projection
    (future_development/nambu_generalized_rpa.md). The vertex of the spin
    alone, which this test had before, gave 107.32, within 1 percent of
    the response at fixed filling for the wrong reason: it removed the
    Curie term through an interaction of the level with itself that the
    mean field does not have, and at T=1e-2 it is off by 0.08 to 0.12 per
    entry. The inverse of a
    kernel with entries of 1e6 leaves a rounding of 5e-7 to 2.2e-6
    relative under the rotations and the shifts, measured for seeds 0 to
    3, and up to 2.6e-5 on the pair basis. The bounds are 1e-4. That
    rounding hides the occupations, so the bare bubble is what tests
    them: with the occupations of the loop it moves by 1.4e-15 of its sum,
    and with occupations recomputed from the energies by 1e-7 to 5e-7.
    The bound is 1e-10."""
    from pyqula.chitk.pairchi import pair_chi_rpa
    from pyqula.chitk import spinchi, rpa
    h, v = _converged_island(filling=0.3, seed=seed)

    # exactly two levels partly filled, both to 0.8
    es = np.linalg.eigvalsh(np.array(h.intra.todense()) if
                            hasattr(h.intra, "todense") else h.intra)
    f = 1./(1. + np.exp(np.clip(es/h.temperature, -700., 700.)))
    partial = f[(f > 1e-6) & (f < 1. - 1e-6)]
    assert len(partial) == 2, "levels partly filled: %s" % partial
    assert np.max(np.abs(partial - 0.8)) < 1e-6

    # a magnetic solution along the seed direction, as in the test above
    # (the field is 2.46 here)
    mtot = h.get_magnetization(mode="field").sum(axis=0)
    assert np.linalg.norm(mtot) > 1.0, "converged to a non-magnetic solution"
    assert abs(np.dot(mtot/np.linalg.norm(mtot), v) - 1.) < 1e-3

    h_axis = h.copy()
    h_axis.global_spin_rotation(vector=[0., 1., 0.], angle=0.5)
    h_generic = h.copy()
    h_generic.global_spin_rotation(vector=[0., 0., 1.], angle=0.17)
    h_generic.global_spin_rotation(vector=[0., 1., 0.], angle=0.31)
    h_generic.global_spin_rotation(vector=[1., 0., 0.], angle=0.08)

    # a shift of h by a constant much smaller than T, which moves only the
    # rounding of its energies; 1e-13 is the case that tells the
    # occupations of the loop from luck, 1e-3 of the trace before
    h_15 = h.copy(); h_15.shift_fermi(1e-15)
    h_13 = h.copy(); h_13.shift_fermi(1e-13)

    # T not given: the dressed response takes the temperature of the loop
    outs = [_trace_imag(hi) for hi in (h, h_axis, h_generic, h_15, h_13)]
    total = np.sum(np.abs(outs[0]))
    # the same series summed in the pair basis
    _, pair = pair_chi_rpa(h, q=[0., 0., 0.], energies=ENERGIES, delta=1e-2,
                           nk=1, T=h.temperature)
    pair = np.array([np.trace(c).imag for c in pair])
    assert total > 1e5 # fixed chemical potential: the Curie term stays
    assert abs(np.sum(np.abs(pair)) - total) < 1e-4*total
    assert_all_consistent(outs, 1e-4*total, "dressed spinchi_full trace on "
                          "a partly filled level under spin rotation")

    def bare(hi): # the bare bubble with the keywords of the dressed one
        kw = spinchi._site_route_kwargs(hi, dict(energies=ENERGIES,
                                                 delta=1e-2))
        chis = rpa.chi_ops_RPA(hi, ops=spinchi._full_spin_operators(hi),
                               V=None, **kw)[1]
        return np.array([np.trace(c).imag for c in chis])
    outs = [bare(hi) for hi in (h, h_axis, h_generic, h_15, h_13)]
    assert_all_consistent(outs, 1e-10*np.sum(np.abs(outs[0])), "bare bubble "
                          "with the occupations of the loop")


def test_pair_basis_bubble_refuses_a_step_on_a_partly_filled_level():
    """pair_chi0 at T=0 takes step occupations, which cannot hold the
    level the loop at filling 0.3 filled to 0.8, whose Curie term
    f(1-f)/T a step misses; at the temperature of the loop it runs"""
    from pyqula.chitk.pairchi import pair_chi0
    h, v = _converged_island(filling=0.3, seed=0)
    pairs = [(0, 0, (0, 0, 0))]
    with pytest.raises(ValueError, match="only in part"):
        pair_chi0(h, pairs, T=0., energies=[0.1])
    chi = pair_chi0(h, pairs, energies=[0.1])
    assert np.all(np.isfinite(chi))
