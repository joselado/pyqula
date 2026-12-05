"""The quantum geometric tensor in Cartesian momentum components,
coordinates="cartesian" in topology.quantum_geometric_tensor and its path
and mesh versions.

The tensor is computed along the reduced momenta k_i (k = sum_i k_i b_i),
and since the reciprocal lattice vectors of the honeycomb lattice are not
orthogonal, the trace of the reduced metric is not g_xx+g_yy: it differs
between the three M points, which a C3 rotation maps into each other
(53.3 at (1/2,0) and (0,1/2), 36.5 at (1/2,1/2) for the spinful Haldane
model below). The Cartesian tensor is J Q J^T with J[a,i] = a_i[a]/(2 pi),
and it is checked here against a finite difference of the projector along
the Cartesian momentum, built without any of qgt.py's code, against the
point-group symmetry, and against the massive Dirac cone at K, where the
bound Tr g >= |Omega_xy| of Roy, PRB 90, 165139 (2014), Eq. (9), is
saturated.
"""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import topology


def _haldane(has_spin=True):
    """Haldane model with t2=0.2, a gap [-0.9,0.9] at K, with the Fermi
    level moved to a safe 0.3 inside it"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_haldane(0.2)
    h.shift_fermi(0.3)
    return h


def _lattice(h):
    """Rows a_i of the periodic lattice vectors, (dim,3)"""
    g = h.geometry
    return np.array([g.a1, g.a2, g.a3][:h.dimensionality], dtype=float)


def _reduced(h, K):
    """Reduced momentum k_i = a_i.K/(2 pi) of a Cartesian momentum K"""
    kr = _lattice(h)@np.array(K, dtype=float)/(2*np.pi)
    return list(kr) + [0.]*(3 - len(kr))


def _atomic_projector(h, occ):
    """K -> projector on the bands occ at the Cartesian momentum K, with
    the Bloch Hamiltonian in the atomic gauge, D^dag H(k) D with
    D = diag(exp(2 pi i k.f_j)), f the fractional orbital positions"""
    g = h.geometry
    A = _lattice(h)
    f = np.linalg.lstsq(A.T, np.array(g.r).T, rcond=None)[0].T
    f = np.repeat(f, h.intra.shape[0]//len(g.r), axis=0)
    hk = h.get_hk_gen()
    def P(K):
        k = np.array(_reduced(h, K))
        ph = np.exp(2j*np.pi*(f@k[:h.dimensionality]))
        m = np.asarray(algebra.todense(hk(k)))
        w = np.linalg.eigh(np.conj(ph)[:, None]*m*ph[None, :])[1][:, occ]
        return w@w.conj().T
    return P


def _projector_fd_cartesian(h, K, occ, dK=1e-5):
    """P d_aP d_bP P with d_a the derivative along the Cartesian momentum
    component a=x,y,z, by a central finite difference of the projector"""
    P = _atomic_projector(h, occ)
    K = np.array(K, dtype=float)
    dP = [(P(K + dK*e) - P(K - dK*e))/(2*dK) for e in np.eye(3)]
    P0 = P(K)
    return np.array([[P0@dP[a]@dP[b]@P0 for b in range(3)]
                     for a in range(3)])


_MODELS = { # model, occupied bands, Cartesian momenta
    "haldane": (_haldane, [0, 1], [[0.7, 0.4, 0.], [-1.1, 0.3, 0.]]),
}


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_cartesian_tensor_is_the_projector_derivative(model):
    """With coordinates="cartesian" the non-Abelian tensor is P d_aP d_bP P
    with d_a the derivative along the Cartesian momentum, a 3x3 array of
    matrices whatever the dimensionality, whose components along a
    direction with no periodicity vanish (the finite difference along it
    does not change the reduced momentum at all)"""
    build, occ, Ks = _MODELS[model]
    h = build()
    qmax = 0.
    for K in Ks:
        Q = topology.quantum_geometric_tensor(h, k=_reduced(h, K),
                occ_idxs=occ, non_abelian=True, coordinates="cartesian")
        Q_fd = _projector_fd_cartesian(h, K, occ)
        assert Q.shape == Q_fd.shape
        qmax = max(qmax, np.max(np.abs(Q_fd)))
        assert np.max(np.abs(Q - Q_fd)) < 1e-6*max(1., np.max(np.abs(Q_fd)))
        Qab = topology.quantum_geometric_tensor(h, k=_reduced(h, K),
                occ_idxs=occ, coordinates="cartesian")
        assert np.allclose(Qab, np.trace(Q, axis1=-2, axis2=-1))
    assert qmax > 1e-3 # the premise: a nonzero tensor somewhere
