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


def _kondo(t, h):
    from pyqula.kondolattice import KondoLatticeHamiltonian
    out = KondoLatticeHamiltonian(h).get_mean_field_hamiltonian(J=2.*t,
            mf=(0.5*t, 0.1*t), nk=20, conduction_electrons=0.8)
    return np.abs(out.hybridization)[0]/t, out.constraint_lambda[0]/t


def _anderson(t, h):
    from pyqula.andersonlattice import AndersonLatticeHamiltonian
    out = AndersonLatticeHamiltonian(h).get_mean_field_hamiltonian(U=3.*t,
            V=t, ef=0.2*t, nk=20)
    return np.abs(out.rotor)[0], out.constraint_lambda[0]/t


def _spinon(t, h):
    from pyqula.spinon import SpinonHamiltonian
    np.random.seed(1)
    out = SpinonHamiltonian(h.geometry).get_mean_field_hamiltonian(J1=t,
            nk=20, T=0.02*t)
    return np.abs(out.get_dict()[(1, 0, 0)][0, 0])/t, 0.


@pytest.mark.parametrize("state", [_kondo, _anderson, _spinon])
def test_the_lattices_of_moments_do_not_depend_on_the_unit_of_energy(state):
    """The hybridization and the multiplier of a Kondo lattice, the rotor of
    an Anderson lattice, both at the default temperature, and the bond of a
    spinon chain, which has no hopping before the loop, are the ones of a
    hopping (an exchange) of one"""
    chain = lambda t: t*geometry.chain().get_hamiltonian(has_spin=True)
    ref = state(1., chain(1.))
    assert ref[0] > 0.1 # a state with a field
    for t in [1e-3, 1e3]:
        assert np.max(np.abs(np.array(state(t, chain(t)))
                - np.array(ref))) < 1e-6


def test_the_jax_loop_without_any_hopping_does_not_depend_on_the_unit():
    """Two sites with a field and an interaction and no hopping, where the
    unit of energy is the coupling. The down level of the second site is
    full, and the one of the first site is at the Fermi energy with the other
    0.6 electrons, so the fields are 1.2, 0.6, 1.36 and 0.36"""
    pytest.importorskip("jax")
    def field(t):
        h = 0.*geometry.bichain().get_hamiltonian(has_spin=True)
        h.add_exchange([0., 0., 0.1*t])
        mf = {(0, 0, 0): np.diag([0.1, -0.1, 0.2, -0.2])*t}
        scf = meanfield.VJinteraction(h, U=t, V1=0.3*t, filling=0.4, nk=4,
                mf=mf, use_jax=True)
        return np.diag(np.array(scf.mf[(0, 0, 0)])).real/t
    assert np.max(np.abs(field(1e-3) - [1.2, 0.6, 1.36, 0.36])) < 1e-3
