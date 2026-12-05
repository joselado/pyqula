
from pyqula import geometry


def test_default_path_of_a_cubic_lattice_reaches_the_band_edges():
    """A simple cubic lattice with t=1 has E(k) = -2(cos kx + cos ky + cos kz)
    and hence band edges at exactly -6 and +6. The default band path used to
    be built from the first two reciprocal vectors only, so it stayed in the
    k3=0 plane and reported a minimum of -2 -- a planar cut sold as the band
    structure of a 3D crystal."""
    h = geometry.cubic_lattice().get_hamiltonian()
    (k, e) = h.get_bands()
    assert abs(e.min() - (-6.)) < 1e-6, e.min()
    assert abs(e.max() - 6.) < 1e-6, e.max()


def test_labelled_three_dimensional_path_uses_the_third_direction():
    """Every high-symmetry label used to sit in the k3=0 plane and the
    closest-replica search had no 3D branch, so a labelled 3D path was
    impossible to write down. G-X-M-G-R must now reach both band edges."""
    h = geometry.cubic_lattice().get_hamiltonian()
    (k, e) = h.get_bands(kpath=["G", "X", "M", "G", "R"])
    assert abs(e.min() - (-6.)) < 1e-6, e.min()
    assert abs(e.max() - 6.) < 1e-6, e.max()
