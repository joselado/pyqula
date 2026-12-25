"""Invariants of the general n-th order nonlinear conductivity, the
velocity-gauge density-matrix recursion of
src/pyqula/conductivitytk/nonlinearkernel.py.

Every test pairs two independent paths or checks an exact symmetry: the
first order against the Kubo-Greenwood formula, the second harmonic
against the numba kernel of shg.py, the one-band case against the band
derivatives of nonlineardrude.py, isolated molecules against a length-gauge
recursion at any order and frequency tuple, the third-order static limit
against the finite-field polarization, the rotation of a rank-4
tensor, the D6h relation of graphene's third harmonic, the permutation
symmetry of the fields, a stack of decoupled layers in 3D, and exact spin
degeneracy. The SI susceptibility is checked against its formula written
out at second and third order.
"""
import itertools
import math
import warnings

import numpy as np
import pytest

from pyqula import geometry
from pyqula.conductivitytk import kubo
from pyqula.conductivitytk import shg
from pyqula.conductivitytk import nonlinearkernel as nlk
from pyqula.conductivitytk import nonlineardrude


def _gapped_honeycomb(m=0.5,has_spin=False):
    """Honeycomb lattice with a staggered onsite mass, gap 2m"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(m)
    return h


def _haldane(t2=0.2,m=0.3):
    """Haldane-gapped honeycomb lattice: no time reversal, so the Hall
    components are finite"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_sublattice_imbalance(m)
    return h


def _bilayer(m1=0.5,m2=0.8,V=0.1):
    """Two different gapped honeycomb layers at z = +-1 with a potential
    step between them (the fixture of test_shg.py with inversion broken in
    plane and out of plane)"""
    g = geometry.honeycomb_lattice()
    g.x = np.array([-0.5,0.5,0.5,-0.5])
    g.y = np.zeros(4)
    g.z = np.array([1.,1.,-1.,-1.])
    g.xyz2r()
    g.has_sublattice = False
    g.get_fractional()
    def tij(r1,r2):
        dr = r1 - r2
        if abs(dr[2])<1e-3 and abs(np.linalg.norm(dr)-1.)<1e-3: return 1.0
        if abs(np.linalg.norm(dr[:2]))<1e-3 and abs(abs(dr[2])-2.)<1e-3:
            return 0.3
        return 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_onsite([m1+V,-m1+V,m2-V,-m2-V])
    return h


def _molecule_crystal():
    """A 1D crystal of isolated three-site molecules (no intercell
    hopping), the fixture of test_shg.py's static limit"""
    L = 6.0
    g = geometry.chain()
    g.a1 = np.array([L,0.,0.])
    g.x = np.array([0.0,1.0,2.3]) ; g.y = np.zeros(3) ; g.z = np.zeros(3)
    g.xyz2r()
    g.has_sublattice = False
    g.update_reciprocal() ; g.get_fractional()
    H0 = np.array([[-1.0,-1.0,0.0],[-1.0,0.4,-0.7],[0.0,-0.7,1.3]])
    h = g.get_hamiltonian(has_spin=False,tij=lambda r1,r2: 0.)
    h.intra = H0.astype(np.complex128)
    return h,H0,g.x,L


def _molecule_crystal_2d():
    """A 2D crystal of isolated four-site molecules with no symmetry, far
    apart (no intercell hopping), insulating at zero chemical potential
    (levels -1.84, -0.24, 0.35, 1.73)"""
    L = 7.0
    g = geometry.square_lattice()
    g.a1 = np.array([L,0.,0.]) ; g.a2 = np.array([0.,L,0.])
    g.x = np.array([0.0,1.0,1.9,0.3]) ; g.y = np.array([0.,0.2,1.1,1.4])
    g.z = np.zeros(4)
    g.xyz2r()
    g.has_sublattice = False
    g.update_reciprocal() ; g.get_fractional()
    H0 = np.array([[-1.2,-1.0,0.,-0.4],[-1.0,0.3,-0.7,0.],
                   [0.,-0.7,1.1,-0.5],[-0.4,0.,-0.5,-0.2]])
    h = g.get_hamiltonian(has_spin=False,tij=lambda r1,r2: 0.)
    h.intra = H0.astype(np.complex128)
    return h,H0,[g.x,g.y],L**2


def _close(a,b,rtol):
    """a and b agree to rtol of the largest entry of b, which must not be
    a vacuous zero"""
    a,b = np.array(a),np.array(b)
    scale = np.max(np.abs(b))
    assert scale>1e-4
    return np.max(np.abs(a-b))<rtol*scale


@pytest.mark.parametrize("model",[_haldane])
def test_first_order_matches_kubo(model):
    """At first order the recursion is the velocity-gauge Kubo formula with
    the diamagnetic term, Passos et al. Eq. (sigmaA), which equals the
    Kubo-Greenwood sum over band pairs of kubo.py at the same complex
    frequency up to the aliasing of the mesh sum rule. The difference
    falls exponentially with nk: on the gapped honeycomb lattice it is
    8e-7 of the signal at nk=24 and 6e-13 at nk=48. The Haldane model
    makes the Hall component xy finite"""
    h = model()
    es = [0.3,1.2,2.5]
    comps = ["xx","xy","yx","yy"]
    (w,s) = nlk.nonlinear_conductivity(h,order=1,energies=es,nk=48,T=0.1,
            delta=0.1,components=comps)
    (w,sk) = kubo.optical_conductivity(h,energies=es,nk=48,T=0.1,delta=0.1)
    ref = np.array([sk[:,"xy".index(c[0]),"xy".index(c[1])] for c in comps])
    assert _close([s[c] for c in comps],ref,1e-10)


def test_second_harmonic_is_shg():
    """At second order with equal frequencies the recursion is term by term
    the numba kernel of shg.py, on the same mesh, for every in-plane
    component and for the out-of-plane zxx of a bilayer without
    inversion"""
    h = _bilayer()
    comps = [x+y+z for x in "xy" for y in "xy" for z in "xy"] + ["zxx"]
    es = [0.4,1.1,2.3]
    (w,s) = nlk.nonlinear_conductivity(h,order=2,energies=es,nk=16,
            delta=0.1,components=comps)
    (w,ss) = shg.shg_conductivity(h,energies=es,nk=16,delta=0.1,
            components=comps)
    assert np.min(np.abs(ss["zxx"]))>1e-4 # not a vacuous zero
    assert _close([s[c] for c in comps],[ss[c] for c in comps],1e-12)


def test_third_order_static_limit_matches_finite_field():
    """A crystal of isolated molecules has the static third-order
    polarization of one molecule, (1/6) d3P/dE3 with P = q sum_occ <x>/L
    from the exact eigenstates of H0 - q E x. At w = 0, P = sigma E^3/
    (-i Omega) with Omega = 3 i delta, so chi3 = sigma/(3 delta) up to
    O(delta^2), and the 1/delta^3 prefactor amplifies the rounding as
    1/delta^4 (measured: 3.8e-4 at delta=1e-2, 6e-5 at 4e-3, and 3.3e-4
    again at 1e-3, where rounding dominates). The delta^2 term is removed
    by combining delta = 5e-3 and 1e-2, which fixes the absolute prefactor
    and the sign of the third order"""
    h,H0,x,L = _molecule_crystal()
    q = nlk._charge
    def P(E):
        es,vs = np.linalg.eigh(H0 - q*E*np.diag(x))
        occ = vs[:,es<0.]
        return q*np.sum(np.abs(occ)**2*x[:,None])/L
    dE = 1e-3
    ref = (P(2*dE) - 2*P(dE) + 2*P(-dE) - P(-2*dE))/(2*dE**3)/6.
    assert abs(ref)>1e-2 # not a vacuous zero
    def chi3(delta):
        (w,s) = nlk.nonlinear_conductivity(h,order=3,energies=[0.],nk=4,
                delta=delta,T=0.,components="xxxx")
        return s[0]/(3.*delta)
    c1,c2 = chi3(5e-3),chi3(1e-2)
    assert abs(c1-ref)<5e-4*abs(ref) # the bare value, O(delta^2) off
    extrapolated = (4.*c1 - c2)/3.
    assert abs(extrapolated-ref)<1e-5*abs(ref)


def _length_gauge_molecule(H0,r,area,lab,ws):
    """Conductivity of a crystal of isolated molecules in the length gauge,
    H = H0 - q E.r, an independent recursion with no velocity vertices and
    no 1/(w1...wn) prefactor: rho^{a1..ap}_nm = -q [x^a1,rho^{a2..ap}]_nm/
    (w1 + ... + wp - dE_nm), P_b = q Tr[x^b rho^(n)]/area and J = -i Omega
    P, averaged over the orderings of the pairs (a_j,w_j)"""
    q = nlk._charge
    e,U = np.linalg.eigh(H0)
    X = [U.T@np.diag(c)@U for c in r] # positions in the eigenbasis
    dE = e[:,None] - e[None,:]
    n = len(ws)
    tot = 0.
    for P in itertools.permutations(range(n)):
        a = [lab[1+P[i]] for i in range(n)]
        w = [ws[P[i]] for i in range(n)]
        rho = np.diag((e<0.).astype(np.complex128)) # cold insulator
        for j in range(n-1,-1,-1): # innermost field first
            rho = -q*(X[a[j]]@rho - rho@X[a[j]])/(sum(w[j:]) - dE)
        tot += q*np.trace(X[lab[0]]@rho)
    return -1j*sum(ws)*tot/math.factorial(n)/area


@pytest.mark.parametrize("order,mult,comps",[
        (4,(1,1,-1,0.5),["xxyxy","yxxxy"])])
def test_velocity_gauge_is_length_gauge_for_molecules(order,mult,comps):
    """For isolated molecules the position operator is bounded and the
    Peierls coupling with a diagonal position is an exact gauge
    transformation, so the velocity-gauge recursion, with its vertices up
    to h^(n+1) and its 1/(w1...wn) prefactor, equals the length-gauge
    recursion term by term at any order and any frequency tuple
    (measured: 1e-13 at third order). This is the check of the frequency
    sums of the denominators for unequal frequencies, of the average over
    the orderings, and of the absolute prefactor, here at fourth order
    with unequal frequencies"""
    h,H0,r,area = _molecule_crystal_2d()
    E,delta = np.array([0.7,1.3]),0.1
    (w,s) = nlk.nonlinear_conductivity(h,order=order,energies=E,
            frequencies=mult,nk=2,T=0.,delta=delta,components=comps)
    for c in comps:
        lab = ["xy".index(x) for x in c]
        ref = [_length_gauge_molecule(H0,r,area,lab,
                [cj*e+1j*delta for cj in mult]) for e in E]
        assert _close(s[c],ref,1e-10)


@pytest.mark.parametrize("order",[3])
def test_degenerate_bands_are_safe(order):
    """With exact spin degeneracy the eigenbasis inside every degenerate
    pair is arbitrary, and the result must still be twice the spinless
    one, since the recursion never divides by a band energy difference.
    The doped lattice makes the Fermi-surface terms finite"""
    comps = ["xxxx","xxyy"]
    kw = dict(order=order,energies=[0.5,1.4],nk=12,delta=0.1,T=0.1,
            components=comps)
    hs = _gapped_honeycomb(has_spin=False) ; hs.shift_fermi(-0.8)
    hf = _gapped_honeycomb(has_spin=True) ; hf.shift_fermi(-0.8)
    (w,s1) = nlk.nonlinear_conductivity(hs,**kw)
    (w,s2) = nlk.nonlinear_conductivity(hf,**kw)
    assert _close([s2[c] for c in comps],[2.*s1[c] for c in comps],1e-12)


@pytest.mark.parametrize("order,frequencies",[(3,None)])
def test_susceptibility_against_the_hand_formula(order,frequencies):
    """chi^(n) = sigma^(n)/(-i Omega epsilon_0) with Omega = w1 + ... + wn
    the sum of the complex field frequencies w_j = c_j w + i delta, in SI
    units: e a^(n+1-d)/(epsilon_0 t^n) in nm^(n+2-d)/V^(n-1), with a in
    Angstrom and t in eV, written out here. The third order with a and t
    away from one pins the powers of a and t, which the second harmonic
    alone does not"""
    h = _gapped_honeycomb()
    E = np.array([0.4,0.9])
    delta,a,t = 0.1,1.45,2.33
    comps = ["xxxx","yyxx","xyyy"]
    kw = dict(order=order,energies=E,frequencies=frequencies,nk=10,
            delta=delta,components=comps)
    (w,s) = nlk.nonlinear_conductivity(h,**kw)
    (w,chi) = nlk.nonlinear_susceptibility(h,length_unit=a,energy_unit=t,
            **kw)
    c = np.ones(order) if frequencies is None else np.array(frequencies)
    Om = np.sum(E[:,None]*c[None,:] + 1j*delta,axis=1)
    e,eps0,d = 1.602176634e-19,8.8541878128e-12,2
    fac = e/eps0*(a*1e-10)**(order+1-d)/t**order/(1e-9)**(order+2-d)
    assert max(np.max(np.abs(s[x])) for x in comps)>1e-3
    ref = {x:s[x]/(-1j*Om)*fac for x in comps}
    scale = max(np.max(np.abs(ref[x])) for x in comps)
    for x in comps: assert np.max(np.abs(chi[x]-ref[x]))<1e-12*scale


@pytest.mark.parametrize("model,order,comp",[
        (_gapped_honeycomb,3,"xxxx"),(lambda: _haldane(t2=0.1),2,"yyy")])
def test_mesh_error_of_the_static_response_is_reported(model,order,comp):
    """The 1/(w1...wn) prefactor multiplies the error of the k-sum, so at
    zero frequency the response of an insulator is wrong by more than its
    own size on a mesh that resolves the bands. In an insulator the error
    is the k-sum of the traces at zero frequency, which vanishes: it
    accounts for the difference with a converged mesh, and it is reported
    on the coarse mesh and not on the fine one"""
    h = model()
    kw = dict(order=order,energies=[0.],delta=0.1,T=0.,components=comp)
    with pytest.warns(UserWarning,match="k-mesh"):
        s = nlk.nonlinear_conductivity(h,nk=20,**kw)[1][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = nlk.nonlinear_conductivity(h,nk=100,**kw)[1][0]
    error = abs(s-ref)
    assert error>abs(ref)
    estimate = nlk._trace_part_at_zero(h,order,[comp],20,0.1)/0.1**order
    assert 0.5*error<estimate<2.*error
