"""From limits.sparse_mean_field_dimension states on, the exact spinful
mean-field loop keeps the interaction, the density matrix and the mean
field as sparse matrices on the coupled pairs. This is a change of storage
only, so the loop must go through the same iterations to the same mean
field as with dense matrices."""
import numpy as np
from pyqula import geometry, limits, meanfield


def test_sparse_and_dense_storage_give_the_same_mean_field(monkeypatch):
    """A honeycomb island just above the threshold, with a Hubbard U and
    a first-neighbor exchange J1, from the antiferromagnetic guess. U
    alone uses the onsite entries; J1 adds the bonds and the x and y
    channels, which are decoupled in a rotated spin frame. The converged
    Hamiltonian, the energy and the number of iterations must not depend
    on the storage, since the convergence check is the same number in
    both"""
    g = geometry.honeycomb_lattice().get_supercell(8)
    g.set_finite() # a 128-site island, 256 states
    h = g.get_hamiltonian()
    assert h.intra.shape[0] >= limits.sparse_mean_field_dimension
    kw = dict(U=2., J1=0.3, filling=0.5, mf="antiferro", tol=1e-8)
    sparse = meanfield.VJinteraction(h, **kw)
    monkeypatch.setattr(limits, "sparse_mean_field_dimension", np.inf)
    dense = meanfield.VJinteraction(h, **kw)
    assert sparse.iterations == dense.iterations
    assert abs(sparse.total_energy - dense.total_energy) < 1e-9
    for d in dense.mf:
        assert np.max(np.abs(sparse.mf[d] - dense.mf[d])) < 1e-9
    m = np.asarray(dense.hamiltonian.intra)
    assert np.max(np.abs(np.asarray(sparse.hamiltonian.intra) - m)) < 1e-9
    # the state is the antiferromagnet, not the trivial fixed point
    mz = (np.diag(m)[0::2] - np.diag(m)[1::2]).real
    assert np.min(np.abs(mz)) > 0.1
