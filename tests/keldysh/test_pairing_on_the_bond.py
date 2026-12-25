"""The Floquet-Keldysh current of leads with their pairing on the bonds.

The biased bond then holds pairing. Its phase is the one of the condensate
it comes from, and the charge it moves is the charge that this condensate
gives to the other side. With one normal lead the same junction is a static
problem in the gauge of the superconductor, where the electrons of the
normal lead are at the energy E-V and the holes at E+V, and that is an
independent reference."""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import geometry
from pyqula import heterostructures
from pyqula.keldyshtk import current as C

DELTA = 1e-4 # broadening of the junctions


def _lead(d, mode="px"):
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    if d == 0.: h.setup_nambu_spinor()
    else: h.add_pairing(delta=d, mode=mode)
    return h


def _junction(hl, hr, c):
    ht = heterostructures.build(hl, hr)
    ht.set_coupling(c)
    ht.delta = DELTA
    return ht


def _dag(m): return np.conjugate(np.swapaxes(m, -1, -2))


def _static_current(ht, V, normal, n=40):
    """The current out of the left lead, with the charge of the bond counted
    on the cell of the normal lead (0 the left one, 1 the right one)"""
    x, w = np.polynomial.legendre.leggauss(n)
    tauz = np.diag([1., 1., -1., -1.])
    pe, ph, one = (np.eye(4)+tauz)/2, (np.eye(4)-tauz)/2, np.eye(4)
    left, right = [algebra.todense(m) for m in (ht.left_coupling,
                                                ht.right_coupling)]
    v = (left + _dag(right))*ht.scale_lc*ht.scale_rc/2
    A = np.zeros((n, 8, 8), dtype=complex)
    less = np.zeros((n, 8, 8), dtype=complex)
    A[:, 4:, :4], A[:, :4, 4:] = -v, -_dag(v)
    s = -1. if normal == 0 else 1.
    for lead, hii in enumerate((ht.left_intra, ht.right_intra)):
        hii = algebra.todense(hii)
        b = slice(4*lead, 4*lead+4)
        parts = ((pe, s*V), (ph, -s*V)) if lead == normal else ((one, 0.),)
        for p, shift in parts:
            e = V*x + shift
            sig = ht.get_selfenergy_batch(e, lead=lead, delta=DELTA,
                                          pristine=True)
            f = (1.*(e < 0))[:, None, None]
            A[:, b, b] += p@((e+1j*DELTA)[:, None, None]*one - hii - sig)@p
            less[:, b, b] += p@(-f*(sig-_dag(sig)) + 2j*DELTA*f*one)@p
    G = np.linalg.inv(A)
    G = G@less@_dag(G)
    read = tauz@_dag(v) if normal == 0 else _dag(v)@tauz
    return V*np.sum(w*np.einsum("ij,qji->q", read, G[:, 4:, :4]).real)


@pytest.mark.parametrize("mode", ["px", "extended_swave"])
@pytest.mark.parametrize("normal", [0, 1])
def test_one_normal_lead_is_a_static_problem(mode, normal):
    leads = [_lead(0.2, mode), _lead(0.2, mode)]
    leads[normal] = _lead(0.)
    ht = _junction(*leads, 0.7)
    I = ht.get_dc_current(0.05, fixed_nmax=4, quadrature="fixed")
    assert abs(I/_static_current(ht, 0.05, normal) - 1.) < 1e-6


def test_mirrored_junction_of_two_superconductors():
    """I_12(V) = -I_21(-V), with different pairings on the two sides"""
    I12 = _junction(_lead(0.2), _lead(0.1), 0.7).get_dc_current(0.25,
            fixed_nmax=6, quadrature="fixed")
    I21 = _junction(_lead(0.1), _lead(0.2), 0.7).get_dc_current(-0.25,
            fixed_nmax=6, quadrature="fixed")
    assert abs(I12+I21) < 1e-8*abs(I12)


def test_jax_integrand_is_the_same_static_problem():
    jax = pytest.importorskip("jax")
    from pyqula.keldyshtk import current_jax
    ht, V = _junction(_lead(0.2), _lead(0.), 0.7), 0.05
    fit = C.build_selfenergy_aaa(ht, V, 2)
    packed = {i: current_jax._pack_selfenergy_aaa(s) for i, s in fit.items()}
    static = current_jax._build_static_system(ht, 2)
    x, w = np.polynomial.legendre.leggauss(2)
    f = jax.jit(jax.vmap(lambda q: current_jax._current_integrand(static,
            packed, V, q, DELTA)))
    I = V/2*np.dot(w, np.asarray(f((x+1)*V/2)))
    assert abs(I/_static_current(ht, V, 1) - 1.) < 1e-4


def test_island_of_several_sites_is_a_chain_of_cells():
    """The finite island of get_central_heterostructure is one block of two
    sites, and the same junction can be written with two blocks of one site"""
    g = geometry.chain().get_supercell(2)
    g.dimensionality = 0
    island = g.get_hamiltonian()
    island.add_onsite(0.3)
    left, right = _lead(0.), _lead(0.2)
    h1 = island.get_central_heterostructure(left=left, right=right)
    h2 = heterostructures.build(left, right, central=[_lead(0.), _lead(0.)])
    I = []
    for ht in (h1, h2):
        ht.delta, ht.scale_lc, ht.scale_rc = DELTA, 0.8, 0.6
        I.append(ht.get_dc_current(0.05, fixed_nmax=2, quadrature="fixed"))
    assert abs(I[0]-I[1]) < 1e-9*abs(I[1])


@pytest.mark.parametrize("side", ["left", "right"])
def test_pairing_of_the_coupling_of_a_normal_lead(side):
    """A coupling set by hand can have pairing on the side of the normal
    lead. The pairing belongs to the only superconductor, and at small V the
    current is the integral of the conductance of the scattering matrix"""
    leads = [_lead(0.), _lead(0.2, "swave")]
    if side == "right": leads = leads[::-1]
    ht = _junction(*leads, 0.7)
    ht.delta, V = 1e-5, 0.02
    px = _junction(_lead(0.2), _lead(0.2), 0.7)
    if side == "left": ht.left_coupling = px.left_coupling
    else: ht.right_coupling = px.right_coupling
    # the part odd in V, since the bands of a lead move with the voltage
    I = [ht.get_dc_current(v, fixed_nmax=2, quadrature="fixed")
         for v in (V, -V)]
    x, w = np.polynomial.legendre.leggauss(4)
    G = [ht.didv(energy=V*(xi+1)/2, method="smatrix") for xi in x]
    assert abs((I[0]-I[1])/2/(V*np.dot(w, G)/2) - 1.) < 1e-3
