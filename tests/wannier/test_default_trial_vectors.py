"""The default initial guess of get_wannier_hamiltonian (no trial_vectors
passed, no disentanglement, not Nambu) is deterministic: h's own orbitals
where the selected bands live, picked by the SCDM column selection
(Damle, Lin and Ying, arXiv:1507.03354) on the wannierization mesh.

It used to be a fresh random matrix on every call, and for the gapped
honeycomb valence band at nk=12 the spread minimization stopped in a local
minimum in 3 calls out of 12: a total spread of about 2.51 instead of 0.3206,
with the Wannier centre away from the site of lower onsite energy. The
returned band was right on the mesh either way (a single band is gauge
invariant there), but the Wannier function, its centre and its spread were
not, and they changed from call to call.
"""
import numpy as np
import pytest

from pyqula import geometry


def _gapped_honeycomb():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([0.8, -0.8]) # the valence band lives on the second site
    return h


def test_repeated_default_calls_give_the_same_minimal_spread_function():
    """Every call lands on the same maximally localized function: spread
    0.3206, centred on the site with the lower onsite energy, with the same
    amplitudes. The old random default fails this: the amplitudes differ by a
    random phase from call to call, and the spread is 2.5 in about a quarter
    of the calls."""
    h = _gapped_honeycomb()
    site = h.geometry.r[1]
    results = [h.get_wannier_hamiltonian(bands=[0, 0], nk=12) for _ in range(4)]
    for hw in results:
        assert abs(hw.wannier_spread_total - 0.3206) < 1e-3
        assert np.linalg.norm(hw.wannier_centres[0] - site) < 1e-6
    first = results[0].wannier_functions
    for hw in results[1:]:
        assert hw.wannier_functions.keys() == first.keys()
        for R, m in first.items():
            assert np.max(np.abs(hw.wannier_functions[R] - m)) < 1e-12


def test_the_wannier_function_follows_a_translation_of_the_origin():
    """A translation of all the sites by half of a1 + a2 changes only the
    origin, so the Wannier function of the valence band has the same spread and
    its centre moves by the same vector."""
    h = _gapped_honeycomb()
    g = h.geometry.copy()
    shift = 0.5 * (g.a1 + g.a2)
    g.r = g.r + shift
    g.r2xyz()
    g.get_fractional()
    h_shifted = g.get_hamiltonian(has_spin=False)
    h_shifted.add_onsite([0.8, -0.8])
    hw, hw_shifted = (x.get_wannier_hamiltonian(bands=[0, 0], nk=8) for x in (h, h_shifted))
    assert abs(hw.wannier_spread_total - hw_shifted.wannier_spread_total) < 1e-7
    assert np.allclose(hw_shifted.wannier_centres, hw.wannier_centres + shift, atol=1e-5)


def test_the_wannier_function_does_not_depend_on_a_far_origin():
    """The same for a translation larger than half of the nk supercell. The
    phases b.r of the overlaps are then beyond pi, where they have to be
    measured from a point close to the function."""
    h = _gapped_honeycomb()
    h_shifted = h.copy()
    g = h_shifted.geometry
    shift = 3.3 * g.a1 + 1.2 * g.a2
    g.r = g.r + shift
    g.r2xyz()
    g.get_fractional()
    hw, hw_shifted = (x.get_wannier_hamiltonian(bands=[0, 0], nk=6) for x in (h, h_shifted))
    assert abs(hw.wannier_spread_total - hw_shifted.wannier_spread_total) < 1e-7
    assert np.allclose(hw_shifted.wannier_centres, hw.wannier_centres + shift, atol=1e-5)
    for R, m in hw.wannier_functions.items():
        assert np.allclose(hw_shifted.wannier_functions[R], m, atol=1e-5)


@pytest.mark.parametrize("nambu", [False, True])
def test_the_wannier_functions_of_distant_wells(nambu):
    """The low states of three deep wells in a supercell are one function on
    each well, with a small spread. With a single k-point the wells are far
    apart compared with the nk supercell, which is the cell itself, so no
    origin is close to the three of them."""
    g = geometry.triangular_lattice().get_supercell(4)
    wells = [0, 3, 12]
    onsite = np.full(16, 20.)
    onsite[wells] = [0., 0.4, 0.8]
    h = g.get_hamiltonian(has_spin=nambu)
    h.add_onsite(list(onsite))
    if nambu: # the 12 states around zero energy, 4 on each well
        h.add_swave(0.3)
    bands = [26, 37] if nambu else [0, 2]
    hw = h.get_wannier_hamiltonian(bands=bands, nk=1)
    assert np.max(hw.wannier_spreads) < 0.02
    distance = np.linalg.norm(hw.wannier_centres[:, None] - g.r[wells], axis=2)
    assert np.max(np.min(distance, axis=1)) < 0.01
    assert np.all(np.sum(distance < 0.01, axis=0) == (4 if nambu else 1))
