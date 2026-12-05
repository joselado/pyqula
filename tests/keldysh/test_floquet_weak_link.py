"""The Keldysh current is the charge leaving the left side through the
biased bond.

It used to be read at the self-energy of the left lead, one cell before the
biased bond and one more per central cell. With a fixed pairing the charge
is not conserved on a superconducting cell, so with a superconducting left
lead that read missed what the pairing of those cells takes: an S-N chain
was 4.8% below its mirror N-S at Delta=0.05 (future_development/
bug_audit_11.md, 6). All the currents here use a fixed quadrature and a
fixed nmax, so that two routes are compared on the same nodes."""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import heterostructures
from pyqula.keldyshtk import current as C


def _lead(Delta):
    h = geometry.chain().get_hamiltonian()
    if Delta != 0.: h.add_swave(Delta)
    else: h.turn_nambu()
    return h


def _junction(hl, hr, c, delta, ncentral=0):
    """ncentral copies of the left lead between the leads: the same
    junction for every ncentral, the left coupling that of the lead and the
    right one c"""
    if ncentral == 0:
        HT = heterostructures.build(hl.copy(), hr.copy())
        HT.set_coupling(c)
    else:
        HT = heterostructures.build(hl.copy(), hr.copy(),
                                    central=[hl.copy() for i in range(ncentral)])
        HT.scale_lc = 1.0
        HT.scale_rc = c
    HT.delta = delta
    return HT


def _current(HT, V, nmax):
    return HT.get_dc_current(V, fixed_nmax=nmax, quadrature="fixed")


@pytest.mark.parametrize("V", [0.07])
def test_mirror_n_s_and_s_n_carry_the_same_current(V):
    """0.1065055642 at V=0.07; before, S-N gave 0.10422 against 0.10649"""
    ns = _current(_junction(_lead(0.), _lead(0.05), 0.5, 1e-4), V, 10)
    sn = _current(_junction(_lead(0.05), _lead(0.), 0.5, 1e-4), V, 10)
    assert abs(sn - ns) < 1e-10*abs(ns)


@pytest.mark.parametrize("T", [0.03])
def test_chain_and_dense_read_the_same_bond(T):
    """the RGF chain, which reads the lead and adds the terms of block 0,
    against the dense inversion read at the bond, on the same two-block
    junction"""
    HT = _junction(_lead(0.1), _lead(0.1), 0.4, 1e-3)
    system = C._prepare_system(HT)
    tauz = algebra.todense(HT.Hl.get_operator("tauz").get_matrix())
    tauz = np.array(tauz, dtype=np.complex128)
    qs = np.array([0.013, 0.07, 0.131])
    a = C.current_integrand_batch(HT, 0.15, qs, 5, tauz, delta=1e-3,
                                  temperature=T, system=system)
    b = C._dense_floquet_integrand(HT, 0.15, qs, 5, tauz, 1e-3, T, {},
                                   system)
    s = [C.current_integrand(HT, 0.15, q, 5, tauz, delta=1e-3,
                             temperature=T, system=system) for q in qs]
    assert np.max(np.abs(a - b)) < 1e-10*np.max(np.abs(b))
    assert np.max(np.abs(np.array(s) - a)) < 1e-10*np.max(np.abs(b))


@pytest.mark.parametrize("left,right,delta,V,nmax", [
    (0.1, 0.1, 1e-4, 0.15, 12),  # S-S
])
def test_central_copies_of_the_lead_change_nothing(left, right, delta, V,
                                                   nmax):
    """a copy of the left lead between the leads is the same junction; the
    current moved by 3.6% per superconducting copy before"""
    c = 0.5
    I0 = _current(_junction(_lead(left), _lead(right), c, delta), V, nmax)
    for n in (1, 2):
        In = _current(_junction(_lead(left), _lead(right), c, delta, n),
                      V, nmax)
        assert abs(In/I0 - 1.) < 2e-4
