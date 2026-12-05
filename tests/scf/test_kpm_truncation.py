"""The truncated recursion of the KPM mean field (kpm_radius,
kpmtk/truncation.py): every tile of starting orbitals runs on the
Hamiltonian restricted to the sites within kpm_radius hops of it.

What has to hold: a radius that covers the system is the full recursion,
the hops are those between sites (a spin flip or an electron-hole entry on
one site is not a hop, a bond across a periodic cell is), and in a gapped
state the density matrix and the self-consistent mean field converge to
the full ones as the radius grows. A metal at zero temperature has no such
convergence and is not tested.
"""
import numpy as np

from pyqula import geometry
from pyqula.kpmtk import densitymatrix_kpm as D
from pyqula.kpmtk import truncation
from pyqula.scftk import sparsemeanfield


def _gapped_island(n=6):
    """A spinful honeycomb island with Rashba coupling and a sublattice
    imbalance, which opens a gap at half filling"""
    g = geometry.honeycomb_lattice().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True, is_sparse=True)
    h.add_rashba(0.2)
    h.add_sublattice_imbalance(0.6)
    return h


def _hubbard_entries(h):
    v = sparsemeanfield.interaction(h, U=3.*np.ones(len(h.geometry.r)))
    return sparsemeanfield.needed_entries(v, h.intra.shape[0])


def _largest(a, b):
    return max(abs(a[d] - b[d]).max() for d in a)


def test_a_radius_covering_the_island_is_the_full_recursion():
    """With every site inside every region, the truncated recursion is the
    full one, density matrix and trace alike, up to the roundoff of a
    different split into blocks"""
    h = _gapped_island()
    needed = _hubbard_entries(h)
    full, (s1, m1) = D.get_dm_kpm_sparse(h, needed, nk=1, npol=60, trace=True)
    cut, (s2, m2) = D.get_dm_kpm_sparse(h, needed, nk=1, npol=60, trace=True,
            radius=1000)
    assert s1 == s2
    assert _largest(full, cut) < 1e-12
    assert np.max(np.abs(m1 - m2)) < 1e-12


def test_the_density_matrix_converges_with_the_radius_in_a_gapped_state():
    """In a gapped state the density matrix decays exponentially, and so
    does the error of the truncation with the radius: here by more than a
    factor of three for every two hops"""
    h = _gapped_island(8)
    needed = _hubbard_entries(h)
    full = D.get_dm_kpm_sparse(h, needed, nk=1, npol=100)
    err = [_largest(full, D.get_dm_kpm_sparse(h, needed, nk=1, npol=100,
            radius=r)) for r in [2, 4, 6, 8]]
    assert all(b < a/3. for (a, b) in zip(err, err[1:])), err
    assert err[-1] < 1e-3
