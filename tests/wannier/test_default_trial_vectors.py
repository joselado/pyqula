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
