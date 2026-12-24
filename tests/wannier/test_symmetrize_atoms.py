"""The onsite term of an orbital with spin is a matrix e + m.sigma. Its
average over the atoms of one specie has the average energy and the average
exchange field, a vector, so it commutes with a rotation of the spin axes,
and without a field it is the average of the spinless Hamiltonian. The
orbitals are read from the file that is given, whatever its name."""
import numpy as np
from scipy.linalg import expm

from pyqula import geometry, wannier

# two A atoms with an s and a pz orbital and one B atom with an s orbital, in
# the order of the Wannier functions: A1 s, A2 s, B s, A1 pz, A2 pz
WIN = """begin atoms_frac
A 0.0 0.0 0.0
A 0.4 0.0 0.0
B 0.7 0.0 0.0
end atoms_frac
begin projections
A:s
B:s
A:pz
end projections
"""


def _hamiltonian(has_spin):
    h = geometry.chain(5).get_hamiltonian(has_spin=has_spin)
    h.add_onsite([0.3, -0.5, 1.1, 2., 0.4])
    return h


def test_the_onsite_matrix_in_spin_is_averaged_over_the_atoms():
    name = "another_name.win"
    with open(name, "w") as f: f.write(WIN)
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                      [[1, 0], [0, -1]]])
    # without a field, the spinful image of the spinless average
    h0, h = _hamiltonian(False), _hamiltonian(True)
    t = np.array(h0.intra)
    for hi in (h0, h): wannier.symmetrize_atoms(hi, "A", input_file=name)
    e = [-0.1, -0.1, 1.1, 1.2, 1.2]
    assert np.allclose(np.diag(h0.intra), e, atol=1e-12)
    assert np.allclose(h0.intra - np.diag(e), t - np.diag(np.diag(t)))
    h0.turn_spinful()
    assert np.allclose(h.intra, h0.intra, atol=1e-12)
    # with a field on each orbital, its average vector, in any spin axes
    m = np.random.default_rng(0).normal(size=(5, 3))
    U = np.kron(np.eye(5), expm(0.35j*np.tensordot([1., -0.6, 0.4], sigma, 1)))
    out = []
    for R in (np.eye(10), U):
        h = _hamiltonian(True)
        h.add_exchange(m)
        h.intra = R@np.array(h.intra)@R.conj().T
        wannier.symmetrize_atoms(h, "A", input_file=name)
        out.append(R.conj().T@np.array(h.intra)@R)
    assert np.allclose(out[0], out[1], atol=1e-12)
    avg = np.array([(m[0] + m[1])/2.]*2 + [m[2]] + [(m[3] + m[4])/2.]*2)
    for i in range(5):
        b = out[0][2*i:2*i+2, 2*i:2*i+2]
        assert np.allclose([np.trace(s@b).real/2. for s in sigma], avg[i],
                           atol=1e-12)
    P = wannier.get_atomic_projection("A", input_file=name)
    assert np.allclose(np.diag(P), [1., 1., 0., 1., 1.])
