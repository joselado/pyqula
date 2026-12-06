"""collinear=True of the mean field diagonalizes spin up and spin down
alone. The density matrix must be the one of the full diagonalization, also
when the Fermi level sits in a level that is degenerate between the two
spins, where the two routes pick different eigenvectors."""
import numpy as np
import pytest
from pyqula import geometry, meanfield
from pyqula.densitymatrix import full_dm_accumulate_sparse_with_fermi
from pyqula.scftk.spinspin import _build_sparse_pairs


def test_spin_blocks_give_the_full_density_matrix_in_a_degenerate_level():
    """A honeycomb island with a collinear antiferromagnet has every level
    twice, once per spin. With one electron less than half filling the
    Fermi level sits in such a pair. The full diagonalization mixes the two
    spins inside it and the block one does not, and both must give the
    same density matrix, with the pair half filled"""
    g = geometry.honeycomb_lattice().get_supercell(4)
    g.set_finite() # a 32-site island, 64 states
    h = g.get_hamiltonian()
    n = h.intra.shape[0]
    filling = (n//2 - 1.)/n
    scf = meanfield.VJinteraction(h, U=2., filling=filling, mf="antiferro",
            collinear=True, maxiter=20, check_convergence=False)
    hmf = scf.hamiltonian # the Hamiltonian of the last iteration
    v = hmf.V # the interaction, which says which entries are needed
    pairs = _build_sparse_pairs([v], list(v), n)
    kw = dict(nk=1, delta=1e-7)
    dm0, mu0 = full_dm_accumulate_sparse_with_fermi(hmf, pairs, filling, **kw)
    dm1, mu1 = full_dm_accumulate_sparse_with_fermi(hmf, pairs, filling,
            collinear=True, **kw)
    es = np.linalg.eigvalsh(np.array(hmf.intra))
    assert np.sum(np.abs(es - mu0) < 1e-9) >= 2 # the Fermi level in a pair
    assert abs(mu1 - mu0) < 1e-10
    for d in dm0:
        assert np.max(np.abs(dm1[d] - dm0[d])) < 1e-10
    # the charge that was asked for, and no entry between the two spins
    assert abs(np.trace(dm1[(0, 0, 0)]).real - n*filling) < 1e-9
    assert not np.any(dm1[(0, 0, 0)][0::2, 1::2])


def test_collinear_refuses_a_term_that_flips_the_spin():
    """A Rashba term couples spin up with spin down, so the two spins
    cannot be diagonalized alone: the loop must say so, since dropping the
    term would give the mean field of another Hamiltonian"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.2)
    with pytest.raises(ValueError):
        h.get_mean_field_hamiltonian(U=2., filling=0.5, mf="antiferro",
                collinear=True, nk=4)
