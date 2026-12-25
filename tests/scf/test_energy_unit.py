"""The mean-field state of a Hamiltonian does not depend on its unit of
energy. With the hoppings and the interaction multiplied by the same number
the moment is the same, for the default tol and for a tol in units of the
hopping. The reference is the gap equation of the antiferromagnet on the
honeycomb lattice at half filling,

    1 = (U/Nk) sum_k 1/(2 sqrt(|f_k|^2 + D^2)) ,  D = U m/2

on the same k-mesh, with |f_k| the band energy without interactions. It has
no solution, and so m=0, for a small U."""
import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import geometry, meanfield


def gap_equation_moment(U, nk):
    """Moment of the antiferromagnet, in units of t=1"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hk = h.get_hk_gen()
    f = np.array([np.max(np.linalg.eigvalsh(np.asarray(hk(k))))
        for k in h.geometry.get_kmesh(nk=nk)])
    def F(D): return U*np.mean(1./(2.*np.sqrt(f**2 + D**2))) - 1.
    if F(1e-8) < 0.: return 0.
    return 2.*brentq(F, 1e-8, U)/U


@pytest.mark.parametrize("t,U,tol", [
    (1e-3, 2.0, None), # no magnet, small hoppings and the default tol
    (1e3, 3.5, 1e-3), # a magnet, large hoppings and a loose tol
    ])
def test_moment_does_not_depend_on_the_unit_of_energy(t, U, tol):
    """The antiferromagnetic moment is the one of the gap equation"""
    nk = 8
    h = t*geometry.honeycomb_lattice().get_hamiltonian()
    scf = meanfield.VJinteraction(h, U=U*t, filling=0.5, nk=nk,
            mf="antiferro", tol=None if tol is None else tol*t)
    m = np.linalg.norm(scf.hamiltonian.get_magnetization(), axis=1)
    assert np.max(np.abs(m - gap_equation_moment(U, nk))) < 1e-3


@pytest.mark.parametrize("t,kwargs", [
    (1e4, dict(solver="fsolve", use_jax=True)),
    (1e-3, dict(solver="anderson")),
    ])
def test_the_solvers_of_scipy_do_not_depend_on_the_unit_of_energy(t, kwargs):
    """The spinless honeycomb lattice has the energy per hopping of the same
    solver at a hopping of one"""
    if kwargs.get("use_jax"): pytest.importorskip("jax")
    def energy(t, **kw):
        h = t*geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
        return meanfield.Vinteraction(h, V1=2.*t, filling=0.5, nk=4, mf="CDW",
                T=0.01*t, **kw).total_energy/t
    assert abs(energy(t, **kwargs) - energy(1., **kwargs)) < 1e-6
