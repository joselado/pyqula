"""Random phase disorder multiplies the hopping between two sites by
exp(i theta_ij), with theta_ij = -theta_ji. It is the phase of a random
vector potential, so it is one phase per bond, in the unit cell or between
two cells, the same for every spin component of the bond, and the opposite
one for the holes.
"""

import numpy as np

from pyqula import disorder, geometry


def _hopping(h):
    d = h.get_multihopping().get_dict()
    return {k: np.asarray(m) for k, m in d.items()}


def _model():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    return h


def test_one_phase_per_bond_and_a_hermitian_hamiltonian():
    np.random.seed(0) # one draw in some thousands is close to zero
    h = _model()
    hd = disorder.phase(h, w=0.8)
    m = hd.get_hk_gen()([0.13, 0.41, 0.])
    assert np.max(np.abs(m - np.conjugate(m).T)) < 1e-12
    t0, t1 = _hopping(h), _hopping(hd)
    phases = []
    for d in t0:
        for i in range(2):
            for j in range(2):
                b0, b1 = [t[d][2*i:2*i+2, 2*j:2*j+2] for t in (t0, t1)]
                s = np.sum(np.conjugate(b0)*b1)/max(np.sum(np.abs(b0)**2), 1e-9)
                assert np.max(np.abs(b1 - s*b0)) < 1e-12
                if i != j and np.max(np.abs(b0)) > 0.1: phases.append(s)
                elif i == j: assert np.max(np.abs(b1 - b0)) < 1e-12 # onsite
    phases = np.array(phases)
    assert len(phases) == 6 # the three bonds of a site, and their reverse
    assert np.max(np.abs(np.abs(phases) - 1.)) < 1e-12
    assert np.min(np.abs(phases - 1.)) > 1e-4 # every bond has one


def test_the_holes_take_the_opposite_phase():
    """The disorder before and after the Nambu doubling is the same"""
    h = _model()
    np.random.seed(1)
    h1 = disorder.phase(h, w=0.8)
    h1.turn_nambu()
    h.turn_nambu()
    np.random.seed(1)
    h2 = disorder.phase(h, w=0.8)
    k = [0.13, 0.41, 0.]
    assert np.max(np.abs(h1.get_hk_gen()(k) - h2.get_hk_gen()(k))) < 1e-12
