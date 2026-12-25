import numpy as np

from pyqula import geometry

_N = 10  # supercell multiplier


def _modulated_chain(amplitude):
    """Chain supercell of _N cells carrying a purely imaginary (hence
    non-Hermitian) onsite modulation commensurate with the supercell."""
    g0 = geometry.chain()
    g = g0.get_supercell(_N, store_primal=True)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    omega = 1. / _N
    h.add_onsite(lambda r: amplitude * 1j * np.cos(np.pi * 2 * omega * r[0]))
    return g, h


def test_unfolding_recovers_the_primitive_chain_dispersion(tmp_path, monkeypatch):
    """Unfolding exists to map a supercell calculation back onto the
    primitive cell's Brillouin zone, so the test of it is that it returns
    the primitive chain: the band carrying the unfolding weight at each k
    must follow E(k) = 2t cos(k), to within the modulation that was added.
    Two further statements, neither of which the old recorded constants
    made:

    * spectral weight is conserved by unfolding -- the weights at each k sum
      to the number of supercell bands;
    * the modulation is i*amplitude*cos, a Hermitian hopping plus i times a
      real diagonal bounded by `amplitude`, so no eigenvalue can acquire a
      larger imaginary part than that.

    The old assertions were sum(es) -- which is sum_k Tr H(k), and the
    cosine modulation averages to zero over the supercell, so it vanishes
    for every amplitude -- sum(ds), the total unfolding weight, and sum of
    the whole get_kdos_bands array, which adds the k and energy *columns*
    to the spectral weights and so is dominated by the mesh coordinates."""
    monkeypatch.chdir(tmp_path)  # get_bands writes BANDS.OUT to cwd
    amplitude = 0.1
    (g, h) = _modulated_chain(amplitude)
    kpath = g.get_kpath() * _N
    (ks, es, ds) = h.get_bands(operator="unfold", kpath=kpath)
    ks, es, ds = np.array(ks), np.array(es), np.array(ds)
    nk = len(kpath)
    nb = len(es) // nk
    E, D = es.reshape(nk, nb), ds.reshape(nk, nb).real

    # spectral weight is conserved (exactly on average over the path; the
    # 3% per-k slack is the left/right eigenvector mismatch of a
    # non-Hermitian Hamiltonian)
    weight = np.sum(D, axis=1)
    assert abs(np.mean(weight) - nb) < 1e-3 * nb
    assert np.allclose(weight, nb, rtol=0.03)
    # ... and no eigenvalue leaves the strip |Im E| <= amplitude
    assert np.max(np.abs(es.imag)) <= amplitude + 1e-8

    # the unfolded band is the primitive chain's
    pristine = 2. * np.cos(2 * np.pi * kpath[:, 0] / _N)
    dominant = E[np.arange(nk), np.argmax(D, axis=1)].real
    assert np.max(np.abs(dominant - pristine)) < amplitude


def _occupied_projector(m):
    """The projector on the states of the matrix m with a negative real
    part of the energy, (1 - sign m)/2, with the matrix sign from its Newton
    iteration, so with no eigenvector"""
    s = np.array(m, dtype=complex)
    for i in range(60): s = 0.5*(s + np.linalg.inv(s))
    return 0.5*(np.eye(len(s)) - s)


def test_the_expectation_value_of_the_unfolding_is_the_biorthogonal_one():
    """h.get_vev() of an operator that has no matrix is Tr(rho A) with the
    biorthogonal rho = sum_occ |R><L|, the projector on the occupied states"""
    g = geometry.chain().get_supercell(4, store_primal=True)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(np.array([0.9+0.8j, -0.9-0.8j, 0.5+0.3j, -0.3-0.3j]))
    op, nk, one = h.get_operator("unfold"), 6, np.eye(4, dtype=complex)
    assert op.matrix is None # the premise, it goes state by state
    ref, hk = 0., h.get_hk_gen()
    ks = g.get_kmesh(nk=nk)
    for k in ks:
        A = np.array([op(one[:, j], k=k) for j in range(4)]).T
        ref = ref + np.diag(A@_occupied_projector(hk(k))).real/len(ks)
    assert np.max(np.abs(h.get_vev("unfold", nk=nk) - ref)) < 1e-9
