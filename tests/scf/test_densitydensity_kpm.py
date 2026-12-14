import numpy as np
import pytest

from pyqula import geometry
from pyqula import islands
from pyqula import specialhopping
from pyqula.kpmtk.densitymatrix_kpm import get_dm_kpm, get_total_energy_kpm, get_fermi4filling_kpm
from pyqula.scftk.densitydensity import get_mf, get_dc_energy


def _v1_interaction_dict(h, V1=1.0):
    """Build the same spin-doubled first-neighbor interaction dictionary
    Vinteraction/Vinteraction_kpm build internally, for a frozen-Hamiltonian
    cross-check (bypassing the SCF loop entirely)."""
    nd = h.geometry.neighbor_distances()
    mgenerator = specialhopping.distance_hopping_matrix([V1/2., 0., 0.], nd[0:3])
    hv = h.geometry.get_hamiltonian(has_spin=False, is_multicell=True,
            mgenerator=mgenerator)
    v = hv.get_hopping_dict()
    for d in list(v.keys()):
        m = v[d]; n = m.shape[0]
        m1 = np.zeros((2*n, 2*n), dtype=np.complex128)
        for i in range(n):
            for j in range(n):
                m1[2*i, 2*j] = m[i, j]
                m1[2*i+1, 2*j] = m[i, j]
                m1[2*i, 2*j+1] = m[i, j]
                m1[2*i+1, 2*j+1] = m[i, j]
        v[d] = m1
    return v


def test_get_dm_kpm_matches_full_dm_for_v1_interaction():
    """get_dm_kpm's selectively-computed density matrix must reproduce the
    same mean field / double-counting energy as exact diagonalization's
    full dense density matrix, for a first-neighbor (V1) interaction on a
    frozen Hamiltonian -- isolating get_dm_kpm's own correctness from any
    SCF convergence-path sensitivity (two independent SCF trajectories can
    settle into distinct, individually valid fixed points even when both
    density-matrix backends are correct)."""
    h = islands.get_geometry(name="honeycomb", n=2, nedges=3).get_hamiltonian()
    h.add_sublattice_imbalance(0.2)  # seed a nontrivial charge pattern
    v = _v1_interaction_dict(h)

    dm_ed = h.get_density_matrix(ds=list(v.keys()), nk=1)
    dm_kpm = get_dm_kpm(h, v, nk=1, npol=300, scale=None)

    mf_ed = get_mf(v, dm_ed)
    mf_kpm = get_mf(v, dm_kpm)
    for d in v:
        diff = np.max(np.abs(mf_ed[d]-mf_kpm[d]))
        assert diff < 1e-2, f"direction {d}: |mf_ed-mf_kpm|={diff}"
    ediff = abs(get_dc_energy(v, dm_ed) - get_dc_energy(v, dm_kpm))
    assert ediff < 1e-2


def test_hubbard_kpm_transverse_mean_field_matches_ed():
    """Regression test: hubbard_kpm builds the onsite Hubbard interaction
    v[(0,0,0)] asymmetrically (mirroring densitydensity.hubbard's own
    convention, which relies on exact diagonalization always returning a
    dense dm block regardless of v's sparsity pattern). If
    required_elements ever again requests only the (i,j) entries where v
    is nonzero -- instead of also requesting the transposed (j,i) entry
    normal_term_ij actually reads for a self-paired onsite direction -- the
    entire transverse-spin (non-collinear) part of the Hubbard mean field
    is silently computed from a zero density matrix instead of its true
    value. A Hamiltonian with a non-collinear (x-direction) exchange field
    gives a density matrix with a genuine nonzero transverse-spin
    component, exercising exactly that path."""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=3)
    h = g.get_hamiltonian()
    h.add_exchange([0.3, 0., 0.])  # transverse (non-z) exchange field
    n = h.intra.shape[0]

    v = dict()
    zero = np.zeros((n, n), dtype=np.complex128)
    for i in range(n//2): zero[2*i, 2*i+1] = 1.5  # hubbard_kpm's own v construction
    v[(0, 0, 0)] = zero

    dm_ed = h.get_density_matrix(ds=[(0, 0, 0)], nk=1)
    dm_kpm = get_dm_kpm(h, v, nk=1, npol=300, scale=None)

    mf_ed = get_mf(v, dm_ed)
    mf_kpm = get_mf(v, dm_kpm)

    transverse_ed = np.array([mf_ed[(0, 0, 0)][2*i+1, 2*i] for i in range(n//2)])
    assert np.max(np.abs(transverse_ed)) > 1e-3, \
        "test setup didn't actually produce a nonzero transverse mean field"
    transverse_kpm = np.array([mf_kpm[(0, 0, 0)][2*i+1, 2*i] for i in range(n//2)])
    diff = np.max(np.abs(transverse_ed - transverse_kpm))
    assert diff < 1e-2, \
        f"KPM transverse-spin Hubbard mean field diverges from ED: {diff}"


def test_get_dm_kpm_matches_full_dm_for_bdg_hamiltonian():
    """required_elements_eh's Nambu-reordering index arithmetic must
    reproduce exact diagonalization's dense (2n)x(2n) density matrix for a
    (spinful) BdG/Nambu Hamiltonian, on a frozen Hamiltonian -- isolating
    get_dm_kpm's has_eh path from SCF convergence-path sensitivity."""
    h = geometry.chain().get_hamiltonian()
    h.turn_nambu()
    n = h.intra.shape[0]//2  # electron-sector (v-space) size
    v = dict()
    zero = np.zeros((n, n), dtype=np.complex128)
    zero[0, 1] += 0.6/2.
    zero[1, 0] += 0.6/2.
    v[(0, 0, 0)] = zero

    dm_ed = h.get_density_matrix(ds=list(v.keys()), nk=8)
    dm_kpm = get_dm_kpm(h, v, nk=8, npol=400, scale=None)

    mf_ed = get_mf(v, dm_ed, has_eh=True)
    mf_kpm = get_mf(v, dm_kpm, has_eh=True)
    for d in v:
        diff = np.max(np.abs(mf_ed[d]-mf_kpm[d]))
        assert diff < 1e-2, f"direction {d}: |mf_ed-mf_kpm|={diff}"


# Regression coverage for two bugs found while adding VJinteraction's own
# integration="kpm" mode: generic_densitydensity/generic_densitydensity_kpm's
# shared mf=None default-guess and MF.pkl-caching logic (densitydensity.py)
# had the same non-Hermitian-guess and shape-mismatch issues that
# spinspin.py's copy of the same pattern was fixed for.


def test_kpm_total_energy_is_the_energy_of_the_kpm_density_matrix():
    """get_total_energy_kpm is Tr(H rho) of the KPM density matrix, read
    from the trace moments with the occupation coefficients of the density
    matrix, so a level at the Fermi energy, which the kernel fills in
    part, adds its occupation times its energy: nothing once H is shifted
    to the Fermi level. Open 6-site chain with 2.5 electrons, so the level
    -0.44504 is half filled. An energy grid cut at the Fermi level kept
    the lower half of the broadened peak of that level and gave -7.9e-3 at
    npol=200, falling as 1/npol; Tr(H rho) is 2.4e-6 off. The second
    route is get_band_energy_kpm, which contracts the density matrix with
    the hoppings, here and on a spinful honeycomb cell on a k-mesh with
    its Fermi level in a band"""
    from pyqula.kpmtk.densitymatrix_kpm import get_band_energy_kpm
    g = geometry.chain().get_supercell(6)
    g.set_finite()
    h = g.get_hamiltonian(has_spin=False)
    filling, npol = 2.5/6, 200
    mu = get_fermi4filling_kpm(h, filling, nk=1, npol=npol)
    es = np.linalg.eigvalsh(h.get_hk_gen()([0., 0., 0.]))
    assert abs(es[2] - mu) < 1e-6 # the Fermi level is on the third level
    h.shift_fermi(-mu)
    exact = np.sum(es[:2] - mu) # the level at mu adds nothing
    etot = get_total_energy_kpm(h, fermi=0.0, nk=1, npol=npol)
    assert abs(etot - exact) < 2e-5, (etot, exact)
    assert abs(etot - get_band_energy_kpm(h, nk=1, npol=npol)) < 1e-12

    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.3)
    h.add_exchange([0.1, 0.05, 0.2])
    h.shift_fermi(0.7)
    etot = get_total_energy_kpm(h, fermi=0.0, nk=4, npol=100)
    assert abs(etot - get_band_energy_kpm(h, nk=4, npol=100)) < 1e-12


def test_kpm_loop_energy_fills_a_degenerate_level_to_its_charge():
    """The energy of the dense KPM loop at a held filling is that of the
    levels filled to the charge, the last one in part. A 6-site ring has
    the levels -2, -1, -1, 1, 1, 2, so 2.5 electrons put 1.5 in the
    degenerate level -1, and without interaction the energy is
    -2 - 1.5 = -3.5. The loop returns the Hamiltonian at the Fermi level of
    the KPM count, where the kernel holds that level 1.7e-2 below zero to
    fill it to three quarters, and the sum of the levels below zero
    counted it as full: -3.5085, 8.5e-3 too low at npol=200 and half of
    that at npol=400. V1=1e-6 keeps the loop and its double counting in
    the call and moves the energy by 5e-7.

    At a temperature the exact engine sums the levels below the Fermi
    level that holds the charge at that temperature, and the KPM loop
    reads the same energy: at T=0.3 that level is 0.33 above the
    degenerate one and the energy is -3.666, not the -3.5 of the levels
    filled at zero temperature.

    The Hamiltonian the loop returns holds the charge of the loop: its
    density matrix, which fills its own levels, has 2.5 electrons. Left
    at the Fermi level of the KPM count, it had the degenerate level
    below zero and its density matrix held 3 electrons, and 2.50056 at
    T=0.3"""
    from pyqula import meanfield
    def ring():
        return geometry.chain().get_supercell(6).get_hamiltonian(
                has_spin=False)
    kw = dict(V1=1e-6, filling=2.5/6, nk=1, verbose=0, write=False,
            mf={(0, 0, 0): np.zeros((6, 6), dtype=np.complex128)},
            load_mf=False)
    def charge(scf): # of the density matrix of the returned Hamiltonian
        return np.trace(scf.hamiltonian.get_density_matrix(nk=1)).real
    scf = meanfield.Vinteraction_kpm(ring(), npol=200, **kw)
    assert scf.converged
    assert abs(scf.total_energy - (-3.5)) < 1e-5, scf.total_energy
    assert abs(charge(scf) - 2.5) < 1e-6, charge(scf)
    hot = meanfield.Vinteraction_kpm(ring(), npol=200, T=0.3, **kw)
    exact = meanfield.Vinteraction(ring(), T=0.3, **kw)
    assert hot.converged and exact.converged
    assert abs(hot.total_energy - exact.total_energy) < 1e-4
    assert abs(exact.total_energy - (-3.5)) > 0.1 # T moves the energy
    assert abs(charge(hot) - 2.5) < 1e-6, charge(hot)


def test_get_total_energy_kpm_rejects_nambu():
    h = geometry.chain().get_hamiltonian()
    h.turn_nambu()
    with pytest.raises(NotImplementedError):
        get_total_energy_kpm(h, fermi=0.0, nk=4, npol=100)
