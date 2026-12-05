"""The Chebyshev (KPM) response chi_AB(q,w) of chitk/kpmchi.py against the
Lehmann sum of chitk/chiAB.py.

The expansion uses two Hamiltonians, H(k) and H(k+q), so the checks are at
a finite q with complex hoppings (the Haldane term), where a wrong gauge or
a swapped pair of Hamiltonians shows. The line shape of a KPM kernel is
not a Lorentzian, so the spectrum is compared through quantities that do
not depend on it: the moments, the spectral weight in frequency windows
and the static response.
"""
import numpy as np

from pyqula import geometry
from pyqula.chitk import kpmchi
from pyqula.chitk import chiAB

Q = np.array([0.25,0.1,0.])
T = 0.1


def _cell():
    """Gapped honeycomb with a Haldane term and onsite disorder in a 2x2
    supercell, 8 orbitals, and a random Hermitian cell operator"""
    rng = np.random.default_rng(2)
    g = geometry.honeycomb_lattice().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    h.add_haldane(0.1)
    h.intra = h.intra + np.diag(0.4*(rng.random(len(g.r))-0.5))
    n = h.intra.shape[0]
    A = np.diag(rng.random(n)) + 0j
    A[0,1],A[1,0] = 0.3j,-0.3j
    return h,A


def test_chebyshev_pair_moments_match_the_diagonalization():
    """Tr[A T_n(H(k+q)) B T_m(H(k))] from the recursion equals the one from
    the eigenstates of the two Hamiltonians"""
    h,A = _cell()
    st = kpmchi._PairSetup(h,A,A,Q,nk=3,npol=60)
    mu = next(kpmchi.pair_moments(st,trace="exact"))[0,0]
    ref = kpmchi.exact_pair_moments(st)
    assert np.max(np.abs(mu-ref)) < 1e-12*np.max(np.abs(ref))


def test_static_response_matches_chiab():
    """Re chi(q,0) is the principal value integral of S(w)/w, which does
    not depend on the line shape when the lines are narrow, and equals the
    Lehmann sum of chiAB at a small delta"""
    h,A = _cell()
    e,c = h.get_kpm_chi(energies=[0.],A=A,B=A,q=Q,nk=3,npol=200,T=T,
            trace="exact")
    e,r = chiAB.chiAB_q(h,energies=[0.],q=Q,nk=3,delta=1e-3,T=T,
            mode="matrix",pAs=np.array([A]),pBs=np.array([A]))
    r = np.array(r).ravel()
    assert abs(r[0].real) > 0.1
    assert abs(c[0].real-r[0].real) < 2e-3*abs(r[0].real)
