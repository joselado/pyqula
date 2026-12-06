import numpy as np

from pyqula import geometry, heterostructures

ENERGY = 0.35


def _asymmetric_junction():
    """A two-channel ribbon junction whose central region is asymmetric,
    so s[0][1] and s[1][0] are genuinely different matrices and swapping
    them is observable."""
    g = geometry.square_ribbon(2)
    hl = g.get_hamiltonian(has_spin=False)
    hr = g.get_hamiltonian(has_spin=False)
    c1 = g.get_hamiltonian(has_spin=False)
    c1.add_onsite(np.array([0.6, -0.3]))
    c2 = g.get_hamiltonian(has_spin=False)
    c2.add_onsite(np.array([-0.2, 0.5]))
    return heterostructures.build(hl, hr, central=[c1, c2])


def test_unitarization_preserves_the_block_order():
    """check_and_fix flattens the S-matrix into one matrix and splits it back.
    The split used to read the off-diagonal blocks transposed --
    sout[0][1] got s3[n:2n,0:n], which is block [1][0] -- so get_smatrix,
    whose default is check=True, returned the two transmission blocks
    interchanged. Unitarization is a small correction, so every block must
    still match the unchecked one closely. Then Tr(t t^dag) of
    get_tmatrix is the conductance that landauer gives from
    Tr(Gamma_R G Gamma_L G^dag), two independent formulas; the two central
    cells make the central part block diagonal, which get_tmatrix used to
    refuse."""
    ht = _asymmetric_junction()
    checked = heterostructures.get_smatrix(ht, energy=ENERGY, check=True)
    raw = heterostructures.get_smatrix(ht, energy=ENERGY, check=False)
    # the two off-diagonal blocks must actually differ, or the test is vacuous
    asymmetry = np.max(np.abs(np.array(raw[0][1]) - np.array(raw[1][0])))
    assert asymmetry > 1e-2
    for i in range(2):
        for j in range(2):
            d = np.max(np.abs(np.array(checked[i][j]) - np.array(raw[i][j])))
            assert d < 1e-2 * asymmetry, (i, j, d)
    ht.delta = 1e-8
    t = np.array(heterostructures.get_tmatrix(ht, energy=ENERGY))
    g_caroli = ht.landauer(ENERGY)
    assert 0.1 < g_caroli < 1.9 # a partial transmission, not a trivial one
    assert abs(np.trace(t @ t.conj().T).real - g_caroli) < 1e-6
