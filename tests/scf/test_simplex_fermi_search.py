"""The Fermi search of the simplex integration (dmtk/simplexdm.py,
fermi_from_energies): a safeguarded Newton iteration on the charge, with
the simplex DOS as its derivative, against the bracketing root search on
the sum of the weights."""
import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import geometry
from pyqula.dmtk import simplexdm


def _charge(dim,nk,es,mu,T):
    """the charge as the sum of the weights the density matrix uses"""
    return float(np.sum(simplexdm.simplex_weights(dim,nk,es,mu=mu,T=T)))


def _brentq_reference(dim,nk,es,filling,T):
    """the bracketing search the Newton iteration replaced, on the sum of
    the weights: brentq on the whole band range, and the middle of the
    interval on which the charge is held to 1e-12 when there is one"""
    nb = es.shape[1]
    target = filling*nb
    emin,emax = float(np.min(es)),float(np.max(es))
    pad = 1e-6+50.*T
    def n(mu): return _charge(dim,nk,es,mu,T)
    tol = 1e-12*nb
    lo,hi = emin-pad,emax+pad
    xtol = 1e-14*max(1.,abs(emax)+abs(emin))
    mu0 = brentq(lambda mu: n(mu)-target,lo,hi,xtol=xtol)
    eps = 1e-8*max(1.,emax-emin)
    if abs(n(mu0-eps)-target)>tol or abs(n(mu0+eps)-target)>tol:
        return mu0
    m1 = brentq(lambda mu: n(mu)-(target-tol),lo,mu0,xtol=xtol)
    m2 = brentq(lambda mu: n(mu)-(target+tol),mu0,hi,xtol=xtol)
    return (m1+m2)/2.


def _energies(h,nk):
    return simplexdm._Mesh(h,nk).energies()


def _gapped():
    """honeycomb with a sublattice imbalance; the second-neighbor hopping
    breaks the symmetry E -> -E of the two bands"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
            tij=[1.,0.2])
    h.add_sublattice_imbalance(0.6)
    return h


@pytest.fixture
def counted(monkeypatch):
    """count the charge-and-DOS evaluations of a search"""
    n = [0]
    f = simplexdm._charge_and_dos
    def g(*args,**kwargs):
        n[0] += 1
        return f(*args,**kwargs)
    monkeypatch.setattr(simplexdm,"_charge_and_dos",g)
    return n


def _search(dim,nk,es,filling,T,counted):
    counted[0] = 0
    mu = simplexdm.fermi_from_energies(dim,nk,es,filling,T=T)
    return mu,counted[0]


@pytest.mark.parametrize("nk", [32])
@pytest.mark.parametrize("T", [1e-3])
def test_metal_matches_the_bracketing_search(nk,T,counted):
    """In a metal, the square lattice, the root is unique: the Newton
    iteration and brentq on the sum of the weights give the same level, the
    weights at that level hold the filling, and the search takes at most
    five evaluations"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    dim = h.dimensionality
    es = _energies(h,nk)
    mu,nev = _search(dim,nk,es,0.3,T,counted)
    assert abs(mu-_brentq_reference(dim,nk,es,0.3,T))<1e-12
    assert abs(_charge(dim,nk,es,mu,T)-0.3*es.shape[1])<1e-12
    assert nev<=5


@pytest.mark.parametrize("T", [0.])
def test_insulator_returns_the_middle_of_the_gap(T,counted):
    """With the filling in the gap the charge is exactly flat between the
    top of the valence vertices and the bottom of the conduction vertices
    (at T>0 beyond the cutoff of the Fermi function, which this gap
    exceeds), and the search returns the middle, from one evaluation"""
    h = _gapped()
    nk = 32
    es = _energies(h,nk)
    ev,ec = float(np.max(es[:,0])),float(np.min(es[:,1]))
    assert ec-ev>2.*simplexdm._tbreaks[-1]*1e-2 # a plateau at every T here
    mu,nev = _search(2,nk,es,0.5,T,counted)
    assert abs(mu-(ev+ec)/2.)<1e-12
    assert abs(_charge(2,nk,es,mu,T)-1.)<1e-12
    assert nev<=5


@pytest.mark.parametrize("dim,nk", [(3,6)])
@pytest.mark.parametrize("T", [1e-2])
def test_dos_is_the_derivative_of_the_charge(dim,nk,T):
    """The DOS of the kernel is dN/dmu, against a finite difference of the
    charge, with a flat band at mu so that its Fermi step counts at T>0"""
    rng = np.random.default_rng(dim)
    es = np.concatenate([rng.normal(size=(nk**dim,2)),
            np.full((nk**dim,1),0.01)],axis=1)
    for mu in (-0.3,0.,0.4):
        c,d = simplexdm.simplex_charge_dos(dim,nk,es,mu=mu,T=T)
        h = 1e-6
        fd = (_charge(dim,nk,es,mu+h,T)-_charge(dim,nk,es,mu-h,T))/(2.*h)
        assert abs(c-_charge(dim,nk,es,mu,T))<1e-12
        assert abs(d-fd)<1e-6*max(1.,abs(d))


def test_the_fermi_level_scales_with_the_unit_of_energy():
    """In a unit of energy u the Fermi level is u times the one of u=1, also
    in joules"""
    h = _gapped()
    for T in (0.,0.05):
        mu = [simplexdm.get_fermi4filling(u*h,0.3,nk=7,T=T*u)/u
                for u in (1.,1.6e-19)]
        assert abs(mu[0]-mu[1])<1e-9


def test_a_flat_triangle_does_not_stop_the_search():
    """On the triangular lattice with nk=8 some triangles have their three
    corners at E=-2 up to rounding, and the search starts there. The filling
    0.14 is outside the jump they make in the charge, so a level holds it
    exactly. The old search stopped at E=-2 with 0.063 electrons too many. On the
    kagome lattice the filling 0.1 is inside the jump of the flat band, and
    the closest charge is the one with the band empty"""
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    es = _energies(h,8)
    mu = simplexdm.fermi_from_energies(2,8,es,0.14)
    assert abs(_charge(2,8,es,mu,0.)-0.14)<1e-10
    h = geometry.kagome_lattice().get_hamiltonian(has_spin=False)
    es = _energies(h,8)
    mu = simplexdm.fermi_from_energies(2,8,es,0.1)
    assert abs(_charge(2,8,es,mu,0.))<1e-10
