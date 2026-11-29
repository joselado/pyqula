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


def _builder(name):
    g = getattr(geometry, name)()
    if name == "pyrochlore_lattice": g.center()
    return g


@pytest.mark.parametrize("name", ["kagome_lattice", "pyrochlore_lattice"])
def test_frustrated_exchange_has_the_bipartite_amplitude(name):
    m = 0.3
    hb = geometry.honeycomb_lattice().get_hamiltonian()
    hb.add_antiferromagnetism(m)
    ref = _exchange_per_site(hb)
    assert np.allclose(ref, m)  # the Neel pattern writes m on each site
    h = _builder(name).get_hamiltonian()
    assert h.geometry.sublattice_number > 2
    h.add_antiferromagnetism(m)
    assert np.allclose(_exchange_per_site(h), m), _exchange_per_site(h)
    # a function of the position gives the same field when it is constant
    h2 = _builder(name).get_hamiltonian()
    h2.add_antiferromagnetism(lambda r: m)
    assert np.allclose(_exchange_per_site(h2), m)
