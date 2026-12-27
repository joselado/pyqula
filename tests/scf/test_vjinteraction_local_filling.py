import numpy as np

from pyqula import geometry
from pyqula import meanfield

# Coverage for the per-site (array) `filling` path added to
# scftk.spinspin._run_anisotropic_scf (VJinteraction/Jinteraction's
# shared SCF core) -- see densitymatrix.full_dm_accumulate_sparse_local_fermi
# for the mechanism (a per-site Lagrange multiplier/local chemical potential,
# warm-started and co-converged with the mean field across the same outer SCF
# loop, since -- unlike a scalar Fermi shift -- there is no single
# diagonalization that gives both the density matrix and the per-site
# potentials at once).


def test_vjinteraction_per_site_filling_converges_to_nonuniform_local_targets():
    """A NON-uniform per-site filling target (0.3/0.7, not a uniform value)
    on a translationally-symmetric 2-site chain supercell must be reached at
    every site individually, not just on lattice average (which a single
    scalar Fermi level could already satisfy without doing anything site-
    resolved). No V/J interaction is active here (V1=0, everything else at
    its default of 0) so this isolates the per-site local-fermi machinery
    itself from the mean-field physics -- lam has to do all the work of
    breaking the lattice's own symmetry to hit different targets on
    otherwise-identical sites."""
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=True)
    filling = np.array([0.3, 0.7])
    scf = meanfield.VJinteraction(h, V1=0.0, mf="ferroZ", nk=24,
            tol=1e-5, mix=0.3, maxiter=2000, filling=filling)
    assert scf.converged, "SCF did not converge"
    occ = scf.local_occupation
    assert np.allclose(occ, filling, atol=5e-3), (occ, filling)
    # scf.lam / scf.hamiltonian.fermi expose the converged per-site
    # potentials as a diagnostic (e.g. for a future SpinonHamiltonian to
    # read back the Lagrange multipliers enforcing the local constraint)
    assert len(scf.lam) == 2
    assert np.allclose(scf.hamiltonian.fermi, scf.lam)


def test_array_filling_through_kpm_matches_exact_diagonalization():
    """integration="kpm" used to refuse a per-site filling. It now takes
    the ED branch's scheme, the site-resolved lam stepped once per
    iteration with the uniform part from the lagged Fermi level and the
    occupation read off the KPM density matrix, on both the dense and the
    sparse engine. On the gapped chain above, with the sparse engine, the
    per-site potentials agree with exact diagonalization to the KPM
    resolution."""
    g = geometry.chain().get_supercell(2)
    filling = np.array([0.3, 0.7])
    kw = dict(U=3.0, J1=0.5, mf="ferroZ", filling=filling, nk=20,
            tol=1e-6, mix=0.3, maxiter=1000, T=0.05)
    np.random.seed(3)
    ed = meanfield.VJinteraction(g.get_hamiltonian(has_spin=True), **kw)
    h = g.get_hamiltonian(has_spin=True)
    h.turn_sparse()
    np.random.seed(3)
    kpm = meanfield.VJinteraction(h, integration="kpm", npol=400, **kw)
    assert ed.converged and kpm.converged
    assert np.allclose(kpm.local_occupation, filling, atol=1e-5)
    assert np.max(np.abs(np.asarray(kpm.lam) - np.asarray(ed.lam))) < 1e-4
    assert abs(kpm.total_energy - ed.total_energy) < 1e-4


def test_equal_fillings_undo_a_staggered_onsite_energy():
    """A half-filled metallic chain with onsite energies +-0.5. The fillings
    of the two sites are equal only when the per-site potentials undo the
    onsite energies, so they differ by 1, whatever U is. A step of fixed
    size goes around this solution and does not converge"""
    h = geometry.chain().get_supercell(2).get_hamiltonian()
    on = np.where(h.geometry.r[:, 0] > 0, 0.5, -0.5)
    h.add_onsite(on)
    scf = meanfield.VJinteraction(h, U=1., mf="ferro", nk=10, T=0.02,
            filling=[0.5, 0.5])
    assert np.allclose(scf.local_occupation, 0.5, atol=1e-5)
    assert abs((scf.lam[0] - scf.lam[1]) - (on[0] - on[1])) < 1e-3


def test_the_filling_per_site_of_a_band_much_narrower_than_U():
    """With U=0.5 and a hopping of 0.03, the Hartree shift U n moves the
    charge between the sites by more than the change it comes from, and the
    loop from a ferromagnetic guess went from one side of the solution to the
    other forever. It reaches the state of the antiferromagnetic guess, which
    converges without that"""
    h = 0.03*geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    kw = dict(U=0.5, filling=[0.4, 0.6], nk=10)
    a, b = [meanfield.VJinteraction(h, mf=mf, **kw)
            for mf in ["ferro", "antiferro"]]
    assert np.allclose(a.local_occupation, [0.4, 0.6], atol=1e-4)
    assert abs(a.total_energy - b.total_energy) < 1e-5
