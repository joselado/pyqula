"""Laurent coefficients of the dc limit of the general nonlinear recursion
(src/pyqula/conductivitytk/nonlineardcfit.py), extracted on a Cauchy
contour in the complex broadening, against the tau-decomposed dc formulas
of nonlineardc.py and the Fermi-sea Drude term of nonlineardrude.py.

With the adiabatic switching every intraband pole of the recursion is
p i delta, so tau^n maps to 1/(n! delta^n) and a one-pole term to
1/delta: A_-2 = sigma^ND/(2 tau^2) and A_-1 = sigma^BCD/tau at second
order, A_-3 = sigma^ND3/(6 tau^3) at third. The two sides share nothing
but the Hamiltonian: the recursion never forms a band velocity, a Berry
curvature or a band derivative. A_0 matches none of the quantum-metric
conventions and is only recorded (future_development/nonlinear_response.md,
"The dc limit and its Laurent structure in delta").
"""
import functools

import numpy as np
import pytest

from pyqula import geometry
from pyqula.multihopping import MultiHopping
from pyqula.conductivitytk import nonlineardc
from pyqula.conductivitytk import nonlineardcfit
from pyqula.conductivitytk import nonlineardrude


s0 = np.eye(2,dtype=np.complex128)
sx = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
sy = np.array([[0.,-1j],[1j,0.]],dtype=np.complex128)
sz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)

T = 0.05
COMPS2 = ["xxx","yxx","xyy","xxy"]


def _two_orbital_square(intra,tx,ty):
    """One site of the square lattice carrying two orbitals (the spin index
    used as an orbital), with onsite matrix intra and hoppings tx along +x
    and ty along +y, their Hermitian partners along -x and -y"""
    g = geometry.square_lattice()
    h = g.get_hamiltonian(has_spin=True)
    dd = {(0,0,0):intra,(1,0,0):tx,(-1,0,0):np.conjugate(tx).T,
          (0,1,0):ty,(0,-1,0):np.conjugate(ty).T}
    h.set_multihopping(MultiHopping(dd))
    return h


def _check_bloch(h,hk):
    """H(k) of h against the closed form hk(Kx,Ky) at a few k-points"""
    hkgen = h.get_hk_gen()
    for k in np.random.default_rng(3).random((4,3)):
        K = 2.*np.pi*k # the square lattice has a = 1
        assert np.allclose(np.asarray(hkgen([k[0],k[1],0.])),hk(K[0],K[1]),
                atol=1e-13)


def _tilted_dirac(mu=0.6,m=0.4,t=0.3):
    """Shibata's tilted massive Dirac lattice model, arXiv:2606.22359,
    H = t sin kx s0 + sin kx sx + sin ky sy + [m + 2 - cos kx - cos ky] sz:
    gap 2m = 0.8 at Gamma, finite Berry curvature dipole and metric"""
    h = _two_orbital_square((m+2.)*sz,-0.5j*t*s0 - 0.5j*sx - 0.5*sz,
                            -0.5j*sy - 0.5*sz)
    _check_bloch(h,lambda kx,ky: t*np.sin(kx)*s0 + np.sin(kx)*sx
            + np.sin(ky)*sy + (m + 2. - np.cos(kx) - np.cos(ky))*sz)
    h.shift_fermi(-mu)
    return h


@functools.lru_cache(maxsize=None)
def _dirac_coefficients(nk,radius=0.12):
    """Contour coefficients of the second-order recursion on the tilted
    Dirac model, powers -3..0"""
    return nonlineardcfit.laurent_coefficients(_tilted_dirac(),order=2,
            radius=radius,npoints=24,nk=nk,T=T,components=COMPS2)


def _coefficient(powers,A,k):
    """A_k out of the array returned for one component"""
    return A[list(powers).index(k)]


def _scale(A):
    """max_k |A_k| over every component, the reference of the zeros"""
    return max(float(np.max(np.abs(a))) for a in A.values())


def test_second_order_contour_leading_coefficients():
    """A_-2 = sigma^ND/(2 tau^2) and A_-1 = sigma^BCD/tau on the tilted
    Dirac model, for two longitudinal and two transverse components, with
    A_-3 and every imaginary part at rounding. Converged: nk=150 and
    nk=300 give the same coefficients, and so does a smaller contour"""
    h = _tilted_dirac()
    p,A = _dirac_coefficients(150)
    assert list(p)==[-3,-2,-1,0]
    scale = _scale(A)
    nd = nonlineardc.nonlinear_dc_conductivity(h,term="drude",tau=1.,nk=150,
            T=T,components=COMPS2)
    bcd = nonlineardc.nonlinear_dc_conductivity(h,term="bcd",tau=1.,nk=150,
            T=T,components=COMPS2)
    assert abs(nd["xxx"])>1e-3 and abs(nd["xyy"])>1e-3 # Drude present
    assert abs(bcd["yxx"])>1e-3 and abs(bcd["xxy"])>1e-3 # BCD present
    for c in COMPS2:
        a = A[c]
        assert abs(_coefficient(p,a,-2)-nd[c]/2.)<1e-6*scale
        assert abs(_coefficient(p,a,-1)-bcd[c])<1e-6*scale
        assert abs(_coefficient(p,a,-3))<1e-12*scale # no pole beyond n
        assert np.max(np.abs(a.imag))<1e-12*scale # real for a real field
    p2,A2 = _dirac_coefficients(300)
    p3,A3 = _dirac_coefficients(150,radius=0.08)
    for c in COMPS2:
        assert np.max(np.abs(A[c]-A2[c]))<1e-8*scale # converged in nk
        assert np.max(np.abs(A[c]-A3[c]))<1e-10*scale # free of the radius


def _split_haldane(B=0.,rashba=0.):
    """Metallic Haldane layer with two spin bands, split by a Zeeman field B
    along z, which leaves the spin conserved, or by a Rashba coupling, which
    does not"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.6)
    h.add_haldane(0.1)
    h.shift_fermi(-0.9)
    if B!=0.: h.add_zeeman([0.,0.,B])
    if rashba!=0.: h.add_rashba(rashba)
    return h


def test_contour_of_two_close_bands():
    """Two bands of opposite spin that a tiny Zeeman field splits have no
    velocity matrix element between them, so they give no pole and the
    coefficients are the ones of zero field, A_0 = 0 of the third order
    included. Bands split by a tiny Rashba coupling do give a pole at that
    distance. There the contour is so small that the rounding of the
    A_-3/delta^3 pole hides A_-1 and A_0, and the call is refused"""
    kw = dict(order=3,nk=8,T=0.3,components="yyyy",powers=[-3,-2,-1,0])
    p,A0 = nonlineardcfit.laurent_coefficients(_split_haldane(),**kw)
    p,A = nonlineardcfit.laurent_coefficients(_split_haldane(B=1e-5),**kw)
    assert abs(A0[2])>0.05 # the A_-1 of the comparison is not small
    assert np.max(np.abs(A-A0))<1e-5
    assert abs(A[3])<1e-10
    with pytest.raises(ValueError,match="not resolved"):
        nonlineardcfit.laurent_coefficients(_split_haldane(rashba=1e-4),**kw)
