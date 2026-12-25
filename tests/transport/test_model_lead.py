"""The model selfenergy of the leads, -i gamma (use_minimal_selfenergy)."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures


@pytest.mark.parametrize("scales", [(0.3, 0.3), (0.3, 1.0)])
def test_the_model_lead_is_a_chain_at_the_band_center(scales):
    """At E=0 the selfenergy of a chain of hopping t is exactly -i t, so the
    model lead with gamma = t is the real one at every coupling. For a
    site at energy e0 between two chains, with the couplings scaled by
    sl and sr, G = 4 sl^2 sr^2/(e0^2 + (sl^2+sr^2)^2)."""
    (sl, sr), e0 = scales, 0.3
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = h.copy()
    hc.add_onsite(e0)
    ht = heterostructures.build(h, h, central=[hc])
    ht.delta = 1e-9
    ht.use_minimal_selfenergy = True
    ht.minimal_selfenergy_gamma = 1.
    ht.scale_lc, ht.scale_rc = sl, sr
    exact = 4*sl**2*sr**2/(e0**2 + (sl**2+sr**2)**2)
    assert np.isclose(ht.didv(energy=0.), exact, rtol=1e-6)
    assert np.isclose(ht.landauer(energy=0.), exact, rtol=1e-6)
