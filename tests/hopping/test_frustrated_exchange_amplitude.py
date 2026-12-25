"""`add_antiferromagnetism(m)` on three or four sublattices (kagome, pyrochlore)
used to write an exchange field of magnitude m*|r| per site, with r the
unnormalized position of a reference cell: 0.577*m on the kagome lattice and
0.612*m on the pyrochlore. The same call on a bipartite lattice gives m. The
magnitude must be m on every lattice, for a number and for a function."""
import numpy as np
import pytest

from pyqula import geometry


def _exchange_per_site(h):
    """Magnitude of the exchange field on each site, from the 2x2 spin block
    of the onsite matrix: half the splitting of its two eigenvalues"""
    m = h.intra
    m = m.toarray() if hasattr(m, "toarray") else np.array(m)
    out = []
    for i in range(m.shape[0]//2):
        e = np.linalg.eigvalsh(m[2*i:2*i+2, 2*i:2*i+2])
        out.append((e[1]-e[0])/2.)
    return np.array(out)


@pytest.mark.parametrize("name", ["kagome_lattice"])
def test_frustrated_exchange_has_the_bipartite_amplitude(name):
    m = 0.3
    hb = geometry.honeycomb_lattice().get_hamiltonian()
    hb.add_antiferromagnetism(m)
    ref = _exchange_per_site(hb)
    assert np.allclose(ref, m)  # the Neel pattern writes m on each site
    h = getattr(geometry, name)().get_hamiltonian()
    assert h.geometry.sublattice_number > 2
    h.add_antiferromagnetism(m)
    assert np.allclose(_exchange_per_site(h), m), _exchange_per_site(h)
    # a function of the position gives the same field when it is constant
    h2 = getattr(geometry, name)().get_hamiltonian()
    h2.add_antiferromagnetism(lambda r: m)
    assert np.allclose(_exchange_per_site(h2), m)


def _exchange_field(h):
    """The exchange field of each site, a vector"""
    m = h.intra
    m = m.toarray() if hasattr(m, "toarray") else np.array(m)
    n = m.shape[0]//2
    return np.array([[m[2*i, 2*i+1].real, -m[2*i, 2*i+1].imag,
                      (m[2*i, 2*i] - m[2*i+1, 2*i+1]).real/2.]
                     for i in range(n)])


def test_pyrochlore_exchange_points_to_the_center_of_the_tetrahedron():
    """The moments along the local axes keep the threefold symmetry of the
    lattice with spin-orbit coupling"""
    g = geometry.pyrochlore_lattice()
    h = g.get_hamiltonian()
    h.add_antiferromagnetism(0.3)
    axes = g.r - np.mean(g.r, axis=0)
    axes = axes/np.linalg.norm(axes, axis=1)[:, None]
    assert np.allclose(_exchange_field(h), -0.3*axes)


def test_one_exchange_value_per_site_is_the_modulus_on_that_site():
    values = [0.3, 0.1, 0.2]
    h = geometry.kagome_lattice().get_hamiltonian()
    h.add_antiferromagnetism(values)
    assert np.allclose(_exchange_per_site(h), values)
