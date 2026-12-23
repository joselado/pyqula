"""The bare response of the pair basis is the one of the site basis.

On a k-mesh, a pair of states with the same energy, E_n(k) = E_m(k+q),
stands for the intraband continuum around it, and the site-basis kernels
(chitk.chiAB.lindhard_pair) give it the term i*delta*f'/(i*delta - omega):
the static Pauli term f' at omega = 0 and zero for |omega| >> delta. Every
pair is of this kind at q = 0, n = m and the spin-degenerate partners, and
at a q on the mesh the nesting pairs E(k) = E(k+q) are too. The pair basis
(chitk.pairchi) used to skip every pair with f_n - f_m = 0, so in a metal
its chi_0 at q = 0 had no Fermi-surface term at all. On the meshes below
(nk = 8, T = 0.1) the two routes then differed by 0.112 at q = 0 on the
square-lattice metal, which is its whole bare response, by 0.436 with an
exchange field, by 0.042 on the honeycomb, and by 7e-3 to 0.25 at the
nested q = (1/4, 1/4), while they agreed to 3e-16 at a generic q. With the
same rule on both routes they agree to 2e-15, static and dynamic.

The pair operators c^dag_a c_b of one site give the site-basis response of
the projectors |a><b| directly, so chiAB_q with those projectors is the
reference, with the same mesh, q, delta and an explicit T on both sides
(T=None means T=delta in chiAB_q and a step in pair_chi0).
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk.chiAB import chiAB_q
from pyqula.chitk.localspinchi import bare_spin_chi
from pyqula.chitk.pairchi import pair_chi0
from testutils import gpu_backend

NK = 8
T = 0.1
ENERGIES = np.array([0., 0.05, 0.5])


def _metal(mz):
    h = geometry.square_lattice().get_hamiltonian()  # spinful
    h.add_onsite(0.4)  # away from half filling
    if mz != 0.: h.add_exchange([0., 0., mz])
    return h


def _both_routes(h, q, delta):
    n = h.intra.shape[0]
    pairs = [(a, b, (0, 0, 0)) for i in range(len(h.geometry.r))
             for a in (2*i, 2*i + 1) for b in (2*i, 2*i + 1)]
    pA, pB = [], []
    for (a, b, _) in pairs:
        m = np.zeros((n, n), dtype=np.complex128)
        m[a, b] = 1.
        pA.append(m)
        pB.append(m.conj().T)
    _, site = chiAB_q(h, energies=ENERGIES, q=q, nk=NK, pAs=np.array(pA),
                      pBs=np.array(pB), delta=delta, T=T)
    site = np.transpose(np.array(site), (1, 2, 0))
    pair = pair_chi0(h, pairs, q=q, energies=ENERGIES, delta=delta, nk=NK,
                     T=T)
    return site, pair


@pytest.mark.parametrize("mz", [0.3])
@pytest.mark.parametrize("q", [[0.25, 0.25, 0.]])
@pytest.mark.parametrize("delta", [1e-2])
def test_the_two_routes_give_the_same_bare_response(mz, q, delta):
    """a q on the mesh with nesting pairs, on the square lattice metal in an
    exchange field"""
    site, pair = _both_routes(_metal(mz), q, delta)
    assert np.max(np.abs(site[:, :, 0])) > 0.05  # not zero against zero
    assert np.max(np.abs(site - pair)) < 1e-12


def test_the_static_uniform_response_is_the_fermi_surface_term():
    """One band per spin: at q = 0 every pair is degenerate, so the whole
    bare response is the degenerate pair term, -f' summed over the mesh in
    the static limit and suppressed as delta/omega at finite frequency.
    Skipping those pairs gave exactly zero here"""
    h = _metal(0.)
    _, pair = _both_routes(h, [0., 0., 0.], 1e-2)
    up = pair[0, 0]  # <<c^dag_up c_up ; c^dag_up c_up>>
    e = np.array([np.linalg.eigvalsh(h.get_hk_gen()(k))[0]
                  for k in h.geometry.get_kmesh(nk=NK)])
    f = 0.5*(1. - np.tanh(0.5*e/T))
    pauli = np.mean(-f*(1. - f)/T)  # the mesh sum of f', per spin
    assert abs(pauli) > 0.05
    assert abs(up[0] - pauli) < 1e-12
    w = ENERGIES[2]
    assert abs(up[2] - pauli*1j*1e-2/(1j*1e-2 - w)) < 1e-12


@pytest.mark.parametrize("on_gpu", [False, True])
def test_the_static_limit_is_kept_at_zero_broadening(on_gpu):
    """At delta = 0 the term of a degenerate pair is its limit, f' at
    omega = 0 and zero at any other frequency, on every route. One site in
    an exchange field along n: the density at q = 0 and the spin along n
    have no element between the two bands, so their bare responses are the
    mesh sum of f' and a quarter of it"""
    if on_gpu: pytest.importorskip("jax")
    h = geometry.square_lattice().get_hamiltonian()  # spinful
    h.add_onsite(0.4)
    field = np.array([0.1, 0.2, 0.3])
    h.add_exchange(field)
    e = np.array([np.linalg.eigvalsh(h.get_hk_gen()(k))
                  for k in h.geometry.get_kmesh(nk=NK)])
    f = 0.5*(1. - np.tanh(0.5*e/T))
    pauli = np.sum(-f*(1. - f)/T)/NK**2
    assert abs(pauli) > 0.05
    kw = dict(q=[0., 0., 0.], energies=np.array([0., 0.5]), delta=0., nk=NK,
              T=T)
    out = {}
    with gpu_backend(on_gpu):
        out["site"] = chiAB_q(h, chi_prec="double", **kw)[1][:, 0, 0]
        pair = pair_chi0(h, [(0, 0, (0, 0, 0)), (1, 1, (0, 0, 0))],
                         chi_prec="double", **kw)
        out["pair"] = np.sum(pair, axis=(0, 1))
        if not on_gpu:
            out["accelerated"] = chiAB_q(h, ij_mode="accelerated",
                                         **kw)[1][:, 0, 0]
            n = field/np.linalg.norm(field)
            spin = bare_spin_chi(h, **kw)[1]
            out["local spin"] = 4.*np.einsum("a,wab,b->w", n, spin, n)
    for route, chi in out.items():
        assert np.max(np.abs(chi - [pauli, 0.])) < 1e-12, (route, chi)
