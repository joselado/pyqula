import numpy as np

from pyqula import geometry, spectrum


def _chain(n, has_spin=True):
    g = geometry.chain().supercell(n)
    g.dimensionality = 0
    return g.get_hamiltonian(has_spin=has_spin)


def test_imaginary_operator_keeps_its_sign():
    """densitymatrix.full_dm builds the transpose of rho, so contracting
    it untransposed evaluates <A*> instead of <A> -- a sign flip for any
    purely imaginary operator (sy, the valley operator, a current). The
    same defect fbee7c9 fixed in spectrum.ev, in a sibling three lines
    below it."""
    h = _chain(4)
    h.add_exchange([0.3, 0.5, 0.2])
    h.add_onsite(0.2)
    (es, ws) = h.get_eigenvectors()
    for name in ["sx", "sy", "sz"]:
        op = h.get_operator(name)
        m = op.get_matrix().toarray()
        ref = sum([np.conjugate(w).dot(m @ w) for (e, w) in zip(es, ws)
                   if e < 0.]).real
        out = np.sum(spectrum.real_space_vev(h, operator=op, nk=1))
        assert abs(out - ref) < 1e-8, name
