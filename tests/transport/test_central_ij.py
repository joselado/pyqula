import numpy as np

from pyqula import geometry


def _finite_chain(n, has_spin=False):
    """A finite (dimensionality=0) open chain, built the same way
    geometry.dimer() turns a periodic cluster into a finite one: take a
    periodic supercell and flag it as dimensionality=0 so .intra alone
    is the whole (open, no wraparound) Hamiltonian."""
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    return g.get_hamiltonian(has_spin=has_spin)


def test_identical_chain_segment_gives_perfect_transmission():
    """Gluing a finite chain segment identical to the leads back between
    two copies of that same lead must reproduce a pristine, gapless 1D
    chain: transmission 1 everywhere inside the band."""
    lead = geometry.chain().get_hamiltonian(has_spin=False)
    hc = _finite_chain(6)
    n = hc.intra.shape[0]
    ht = hc.get_central_heterostructure(0, n-1, left=lead, right=lead)
    ht.delta = 1e-6
    es = np.linspace(-1.8, 1.8, 15)  # strictly inside the [-2,2] chain band
    Ts = [ht.landauer(e) for e in es]
    assert np.allclose(Ts, 1.0, atol=1e-3)
