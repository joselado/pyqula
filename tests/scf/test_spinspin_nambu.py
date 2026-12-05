import numpy as np

from pyqula import geometry
from pyqula import meanfield
from pyqula.superconductivity import get_eh_sector

MAXERROR = 1e-6


def test_szsz_on_nambu_matches_normal_state_electron_sector():
    """SzSz on a BdG (Nambu) Hamiltonian must converge to a purely magnetic
    state -- densitydensity()'s existing has_eh dispatch already handles
    the electron+anomalous Wick decoupling generically for any v matrix,
    with no changes needed in SzSz itself -- whose electron sector exactly
    matches the non-Nambu SzSz result, with zero anomalous (pairing) mean
    field spontaneously generated (SzSz alone has no attractive channel to
    seed pairing)."""
    g = geometry.chain()

    h_normal = g.get_hamiltonian(has_spin=True)
    scf_normal = meanfield.SzSz(h_normal, J1=-2.0, mf="ferroZ", nk=10,
            tol=MAXERROR, mix=0.3, filling=0.2)
    assert scf_normal.converged
    # mode="field": the Nambu side below extracts its z-magnetization
    # from the mean-field matrix itself, so this must be the same
    # quantity, not the moment the field induces
    m_normal = scf_normal.hamiltonian.get_magnetization(mode="field")

    h_nambu = g.get_hamiltonian(has_spin=True)
    h_nambu.setup_nambu_spinor()
    scf_nambu = meanfield.SzSz(h_nambu, J1=-2.0, mf="ferroZ", nk=10,
            tol=MAXERROR, mix=0.3, filling=0.2)
    assert scf_nambu.converged
    mf_full = np.array(scf_nambu.hamiltonian.intra) - np.array(scf_nambu.hamiltonian0.intra)
    ee = get_eh_sector(mf_full, i=0, j=0)
    eh = get_eh_sector(mf_full, i=0, j=1)

    assert np.max(np.abs(eh)) < 1e-8, "SzSz should not spontaneously pair"
    # the electron sector's own z-magnetization must match the non-Nambu run
    mz_nambu = (ee[0, 0] - ee[1, 1]).real/2
    mz_normal = np.mean(m_normal[:, 2])
    assert np.isclose(mz_nambu, mz_normal, atol=1e-3), (mz_nambu, mz_normal)


def test_jinteraction_afm_isotropic_induces_rvb_pairing():
    """Antiferromagnetic isotropic J (NO V/U at all) must be able to
    spontaneously induce a purely superconducting, gauge-invariant BdG mean
    field on its own: Wick's theorem does not care that Sa_i Sa_j started
    life as an exchange interaction rather than a density-density one (it
    is one, in the spin-orbital basis -- see _build_v's docstring), so
    mean-field theory can equally decouple an antiferromagnetic exchange
    into a singlet-pairing channel instead of a Neel one -- the same
    physics behind RVB (resonating-valence-bond) theories of
    exchange-driven superconductivity.

    Seeded with an explicit, small onsite s-wave pairing term at a random
    U(1) phase (rather than mf="random", which draws independent noise for
    every matrix entry with no coherent overlap with the actual
    zero-magnetization singlet-pairing instability -- empirically found to
    converge to the trivial zero-pairing fixed point on a sizeable fraction
    of draws instead, making the test flaky), the resulting gap and total
    energy must be independent of the seed's arbitrary phase, the pairing
    analogue of the magnetic order parameter's direction being arbitrary in
    test_jinteraction_isotropic_on_nambu_preserves_su2_symmetry above -- and
    the gap must be a real, non-numerical-noise magnitude, not just
    "technically nonzero". Contrast with
    test_jinteraction_isotropic_on_nambu_preserves_su2_symmetry (same J
    magnitude, ferromagnetic sign): a ferromagnetic instability has no
    singlet-pairing tendency to decouple into, and stays unpaired even
    with a random (not just magnetic) seed -- see
    test_jinteraction_fm_isotropic_stays_unpaired_even_with_random_seed."""
    g = geometry.bichain()
    h0 = g.get_hamiltonian()
    rng = np.random.default_rng(9)
    gaps = []
    etots = []
    for _ in range(3):
        phase = np.exp(1j*2*np.pi*rng.random())
        h = h0.copy()
        h.turn_nambu()
        guess = h.copy()
        guess.add_swave(0.1*phase)
        scf = meanfield.Jinteraction(h, J1x=2.0, J1y=2.0, J1z=2.0,
                mf=guess, nk=20, tol=MAXERROR, mix=0.15, maxiter=3000,
                filling=0.3)
        assert scf.converged
        gaps.append(scf.hamiltonian.get_gap())
        etots.append(scf.total_energy)
    gaps = np.array(gaps)
    etots = np.array(etots)
    assert np.min(gaps) > 0.05, gaps
    assert np.max(np.abs(gaps - np.mean(gaps))) < 1e-4, gaps
    assert np.max(np.abs(etots - np.mean(etots))) < 1e-4, etots


def test_vjinteraction_v_only_on_nambu_matches_vinteraction():
    """VJinteraction with only V1 (no exchange) on a BdG Hamiltonian must
    reduce exactly to Vinteraction's existing, already-validated Nambu
    (spin-triplet superconductivity) treatment, including total_energy.

    This also regression-tests a real bug in densitydensity.py's total
    energy computation (shared by Vinteraction and, through vd,
    VJinteraction), found and fixed while checking that VJinteraction
    gives the same result in a supercell as in a minimal cell:
    get_dc_energy(v, dm) assumes dm's shape matches v's (2n, never
    Nambu-doubled), but the total-energy code used to pass it the full,
    un-extracted Nambu-sized density matrix for a BdG Hamiltonian, silently
    reading the wrong entries -- giving a total energy that was not even
    consistent between a primitive cell and a supercell of the same
    system (see test_vjinteraction_nambu_supercell_consistency).

    From mf="random" at the default mix=0.1 the VJinteraction loop needs
    523 to 998 iterations (40 seeds, all to the same state), against the
    maxiter=1000 limit, so whether it converged depended on how many random
    numbers the tests before this one drew. At mix=0.5 the same 40 seeds
    converge in 110 to 196 iterations to energies within 7e-7 of each other,
    so the loop runs at mix=0.5; the seed only keeps the run reproducible."""
    np.random.seed(0)
    g = geometry.bichain()
    h0 = g.get_hamiltonian()

    h1 = h0.copy()
    h1.add_exchange([0.3, 0., 0.])
    h1.turn_nambu()
    scf_v = meanfield.Vinteraction(h1, V1=-2.0, filling=0.3, mf="random",
            nk=20, tol=MAXERROR)

    h2 = h0.copy()
    h2.add_exchange([0.3, 0., 0.])
    h2.turn_nambu()
    scf_vj = meanfield.VJinteraction(h2, V1=-2.0, filling=0.3, mf="random",
            nk=20, tol=MAXERROR, mix=0.5)

    assert scf_v.converged and scf_vj.converged
    assert np.isclose(scf_v.hamiltonian.get_gap(), scf_vj.hamiltonian.get_gap(),
            atol=1e-3)
    assert np.isclose(scf_v.total_energy, scf_vj.total_energy, atol=1e-3), \
        (scf_v.total_energy, scf_vj.total_energy)
