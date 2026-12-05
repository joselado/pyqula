"""Normalization of the local Chern marker of topology.real_space_chern.

The marker of a site is divided by the area the site occupies, which makes
it the Chern number deep inside a crystal. The area used to be estimated
from the number of sites inside a disk of radius r_max/sqrt(3) around the
origin; that disk does not fit inside a triangular island (its radius is
larger than the inradius), so the estimate took in the empty corners and
the marker read 3% low there (0.9688 instead of 1 at the center of the
triangular Haldane island below) and 1.1% high on a square island (1.0110).
Each site now takes the area of its Voronoi cell (topologytk.realspace.
site_areas), which for this island is exactly the area per site of the
honeycomb lattice, so the interior reads the Chern number to within the
exponentially small finite-size error of the island.
"""
import numpy as np
import pytest

from pyqula import islands
from pyqula import topology
from pyqula.topologytk.realspace import site_areas

AREA_PER_SITE = 3*np.sqrt(3)/4 # honeycomb lattice, first-neighbor distance 1


def _triangle():
    return islands.get_geometry(name="honeycomb", n=8, nedges=3)


@pytest.mark.parametrize("island", [_triangle])
def test_every_site_of_a_honeycomb_island_gets_the_area_per_site(island):
    """Interior cells are exactly the lattice's area per site, and the sites
    at the edge, whose cells are open, take the mean of the others"""
    areas = site_areas(island())
    assert np.allclose(areas, AREA_PER_SITE, rtol=1e-8), (areas.min(),
                                                          areas.max())
