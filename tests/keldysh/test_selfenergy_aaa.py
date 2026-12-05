
import numpy as np

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.aaatk.aaa import aaa
from pyqula.aaatk.selfenergy_aaa import SelfenergyAAA


def _superconducting_localprobe():
    h = geometry.chain().get_hamiltonian(); h.shift_fermi(1.); h.add_swave(0.1)
    lead = geometry.chain().get_hamiltonian(); lead.shift_fermi(1.); lead.add_swave(0.1)
    lp = LocalProbe(h, lead=lead, delta=1e-3)
    lp.T = 0.3
    return lp


def test_aaa_reproduces_a_function_with_nearby_poles():
    """Sanity check of the bare AAA algorithm on a hand-built target with
    two narrow near-real-axis poles plus a smooth part -- the same
    structural shape (poles/resonances riding on a smooth background) a
    retarded self-energy has, but with a known closed form to check
    against exactly."""
    p1, p2 = 0.3 - 1e-3j, -0.5 - 2e-3j
    f = lambda x: 1.0/(x-p1) + 0.7/(x-p2) + 0.2*np.sin(3*x)
    Z = np.linspace(-1, 1, 4000)
    r, zj, fj, w, errvec = aaa(f(Z), Z, tol=1e-12, mmax=60)
    assert len(zj) < 20  # far fewer support points than candidate points
    test = np.linspace(-0.99, 0.99, 11)
    assert np.max(np.abs(r(test)-f(test))/np.abs(f(test))) < 1e-8
    # scalar and vectorized evaluation paths must agree
    for x in test:
        assert abs(r(complex(x)) - r(np.array([x]))[0]) < 1e-12


def test_selfenergy_aaa_matches_direct_sancho_rubio():
    """SelfenergyAAA's interpolated self-energy must reproduce the direct
    Sancho-Rubio/bloch_selfenergy solve (keldyshtk.current._cached_selfenergy's
    other branch) to well within its requested tolerance, for both the
    probe lead (surface Green's function) and the sample-site environment
    (bulk Green's function) -- the two get_selfenergy(lead=...) branches
    LocalProbe.get_selfenergy dispatches between."""
    lp = _superconducting_localprobe()
    delta = lp.delta
    voltage, nmax_max = 0.02, 12
    erange = (nmax_max+1)*abs(voltage)
    for lead in (0, 1):
        def get_se(e, lead=lead):
            return lp.get_selfenergy(e, lead=lead, delta=delta,
                                      pristine=True, numba=True)
        dim = lp.lead.intra.shape[0]
        interp = SelfenergyAAA(get_se, dim, -erange, erange, delta,
                                tolerance=1e-6)
        assert interp.converged
        for e in np.linspace(-0.85*erange, 0.85*erange, 7):
            true = get_se(e)
            approx = interp(e)
            err = np.max(np.abs(approx-true))/max(np.max(np.abs(true)), 1e-10)
            assert err < 1e-4


def _non_hermitian_two_orbital_chain():
    """A two-orbital lead with a generic complex inter-cell block, whose
    self-energy has a band-edge peak of |Sigma|~10 in [-3.5,3.5] and is
    four to a thousand times smaller elsewhere."""
    from pyqula.multihopping import MultiHopping
    rs = np.random.RandomState(1)
    T = 0.6*(rs.randn(2, 2)+1j*rs.randn(2, 2))
    rs = np.random.RandomState(2)
    A = 0.4*(rs.randn(2, 2)+1j*rs.randn(2, 2))
    h = geometry.chain().get_supercell(2).get_hamiltonian(has_spin=False)
    h.set_multihopping(MultiHopping({(0, 0, 0): A+A.conj().T,
            (1, 0, 0): T, (-1, 0, 0): T.conj().T}))
    return h


def test_selfenergy_aaa_converged_means_locally_accurate():
    """converged=True must mean the fit is within `tolerance` of the self-
    energy where it is evaluated, not of its largest value in the window.
    The criterion used to be relative to the window maximum, and on this
    lead it reported converged=True with a 10% error at E~1.4, where |Sigma|
    is small against its band-edge peak; the fit's own stopping rule had the
    same normalization. Checked against direct solves on a grid the fit
    never saw, relative to |Sigma| there with the broadening as the floor."""
    h = _non_hermitian_two_orbital_chain()
    ht = heterostructures.build(left=h, right=h, central=[h])
    delta = 1e-4
    get_se = lambda e: ht.get_selfenergy(e, lead=0, delta=delta,
            pristine=True, numba=True)
    get_se_batch = lambda es: ht.get_selfenergy_batch(es, lead=0,
            delta=delta, pristine=True)
    interp = SelfenergyAAA(get_se, 2, -3.5, 3.5, delta, tolerance=1e-3,
            get_selfenergy_batch=get_se_batch)
    assert interp.converged
    es = np.linspace(-3.4, 3.4, 401)
    true = np.array(get_se_batch(es))
    err = np.max(np.abs(interp.call_batch(es)-true), axis=(1, 2))
    local = np.max(np.abs(true), axis=(1, 2))
    assert np.max(err/(local+delta)) < 1e-3 # 9e-5 when measured, 0.1 before
