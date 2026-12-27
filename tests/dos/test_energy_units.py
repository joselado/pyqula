"""The spectral functions do not depend on the unit of energy. When every
energy of a Hamiltonian is multiplied by s, a density of states is divided by
s and nothing else changes, so the default broadenings and the default window
of the Chebyshev expansion have to follow the hopping. A fixed one hides every
feature of a Hamiltonian written in meV, and gives separate peaks for one with
a large hopping."""
import functools

import numpy as np
import pytest

from pyqula import geometry, dos, ldos, embedding, green
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.fermisurfacetk.spinsplitting import spin_splitting_density


def _h(g, s, zeeman=0.):
    h = g.get_hamiltonian(has_spin=zeeman != 0.)
    if zeeman: h.add_zeeman([0., 0., zeeman])
    return h*s


def _defect(g, s, **kwargs):
    """An onsite defect of one hopping in the infinite system"""
    h = _h(g, s)
    m = h.copy()
    m.add_onsite(s)
    return embedding.Embedding(h, m=m, **kwargs)


def _mesh_defect(s):
    """The same in 2d, with a sum over a mesh tied to the broadening"""
    eb = _defect(SQUARE, s)
    eb.gf_mode = "renormalization"
    return eb


def _ultracell(s):
    return _h(CHAIN, s).get_ultracell(4,
            onsite=lambda r: 0.3*s*np.cos(np.pi*r[0]/2.))


@functools.lru_cache(maxsize=None)
def _loop(kind):
    h = CHAIN.get_hamiltonian(has_spin=True)
    if kind == "kondo": return KondoLatticeHamiltonian(h
            ).get_mean_field_hamiltonian(J=4., filling=0.5, nk=20,
            mf=([2.+0j], [0.]))
    return AndersonLatticeHamiltonian(h).get_mean_field_hamiltonian(U=4.,
            V=1., electrons=1.8, nk=8, T=5e-2)


def _heavy(kind, s):
    """The converged state of a Kondo or an Anderson lattice in another unit
    of energy"""
    h0 = _loop(kind)
    h = h0*s
    if kind == "anderson":
        for a in ["hubbard_U", "constraint_lambda", "rotor_coupling"]:
            setattr(h, a, np.array(getattr(h0, a))*s)
        h.anderson_bonds = [(c, m, R, t*s) for (c, m, R, t)
                in h0.anderson_bonds]
    return h


CHAIN = geometry.chain()
SQUARE = geometry.square_lattice()
HONEYCOMB = geometry.honeycomb_lattice()
ISLAND = geometry.honeycomb_lattice()
ISLAND.dimensionality = 0
ES = np.array([0.31, 0.99, 1.7]) # the chain has a level at 1 on 6 k-points

# each one returns a density per unit energy with the default broadening
ROUTINES = {
    "grid": lambda s: _h(HONEYCOMB, s).get_dos(energies=ES*s, nk=20,
        write=False)[1],
    "green": lambda s: _h(CHAIN, s).get_dos(energies=ES*s, mode="Green",
        write=False)[1],
    "kpm": lambda s: _h(CHAIN, s).get_dos(energies=ES*s, mode="KPM", nk=6,
        random=False, write=False)[1],
    "adaptive": lambda s: _h(CHAIN, s).get_dos(energies=ES*s,
        mode="adaptive", write=False)[1],
    "surface": lambda s: dos.bulkandsurface(_h(CHAIN, s), energies=ES*s,
        write=False)[2],
    "ldos": lambda s: _h(CHAIN, s).get_ldos(e=0.31*s, nrep=1, write=False)[2],
    "ldos of a mesh": lambda s: _h(HONEYCOMB, s).get_ldos(e=0.31*s, nk=20,
        nrep=1, write=False)[2],
    "ldos of an island": lambda s: ldos.ldos0d(_h(ISLAND, s), e=0.31*s,
        write=False),
    "ldos of a site": lambda s: ldos.dos_site_kpm(_h(CHAIN, s),
        energies=ES*s, nk=6)[1],
    "ldos of a finite chain": lambda s: ldos.ldos_finite(_h(CHAIN, s),
        e=0.31*s, write=False)/s, # each level has height 1
    "atomic ldos": lambda s: _h(HONEYCOMB, s).get_ldos(e=0.31*s, nk=4,
        projection="atomic", write=False)[2],
    "k-resolved": lambda s: _h(HONEYCOMB, s).get_kdos_bands(energies=ES*s,
        nk=6, write=False)[2],
    "surface k-resolved": lambda s: _h(HONEYCOMB, s).get_surface_kdos(
        energies=ES*s, nk=4, write=False)[2],
    "fermi surface": lambda s: _h(HONEYCOMB, s).get_fermi_surface(e=0.9*s,
        nk=10, write=False)[2],
    "spin splitting": lambda s: spin_splitting_density(
        _h(CHAIN, s, zeeman=0.3), nk=10, energies=ES*s)[1]/s**2,
    "defect": lambda s: _defect(CHAIN, s).get_gf(energy=0.31*s),
    "defect on a mesh": lambda s: _mesh_defect(s).get_gf(energy=0.31*s),
    "defect map": lambda s: _defect(HONEYCOMB, s).get_ldos(energy=0.31*s,
        write=False)[2],
    "green operator": lambda s: green.green_operator_batch(_h(CHAIN, s),
        ES*s),
    "bloch green": lambda s: _h(CHAIN, s).get_gk_gen()(k=[0.25, 0., 0.],
        e=1e-3*s),
    "ultracell k-resolved": lambda s: _ultracell(s).get_kdos_bands(
        energies=ES*s, nk=6, write=False)[2],
    "ultracell": lambda s: _ultracell(s).get_dos(energies=ES*s,
        write=False)[1],
    "qpi": lambda s: _h(SQUARE, s).get_qpi(mode="tmatrix", impurity=s, nk=8,
        energies=ES*s, write=False)[2],
    "qpi of the bands": lambda s: _h(SQUARE, s).get_qpi(mode="response",
        nk=8, energies=ES*s, write=False)[2],
    "qpi impurity": lambda s: _h(SQUARE, s).get_qpi_impurity(nsuper=4,
        energies=ES*s, impurities=[{"index": 0, "onsite": s}],
        write=False)[3],
    "composite fermion": lambda s: _heavy("kondo", s
        ).get_composite_spectral_function(nk=5)[2]["cc"],
    "cotunneling": lambda s: _heavy("kondo", s).get_cotunneling_didv(
        energies=ES*s)[1],
    "moments": lambda s: _heavy("kondo", s).get_moment_spinchi(
        q=[0.1, 0., 0.], energies=ES*s, nk=20)[1],
    "slave rotor": lambda s: _heavy("anderson", s
        ).get_composite_spectral_function(nk=5)[2]["ff"],
    "spinons": lambda s: _heavy("anderson", s).get_moment_spinchi(
        q=[0.1, 0., 0.], energies=ES*s, nk=8)[1],
}


@pytest.mark.parametrize("name", ROUTINES)
def test_default_broadening_follows_the_hopping(name):
    out = []
    for s in [1., 1e-3, 1e3]:
        np.random.seed(1) # the random vectors of the KPM trace
        out.append(np.array(ROUTINES[name](s))*s)
    assert np.max(np.abs(out[0])) > 0.
    for o in out[1:]: assert np.allclose(o, out[0], rtol=1e-6,
            atol=1e-6*np.max(np.abs(out[0])))


def test_a_hopping_that_is_only_rounding_is_no_unit_of_energy():
    """0.1+0.1+0.1-0.3 leaves hoppings of 1e-17, and the DOS is then the one
    of isolated sites at the energy 0.2"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    atoms = h*0.1 + h*0.1 + h*0.1 - h*0.3
    assert 0. < np.max(np.abs(atoms.intra)) < 1e-15 # it is not exactly zero
    atoms.add_onsite(0.2)
    exact = h*0.
    exact.add_onsite(0.2)
    es = np.linspace(-1., 1., 201)
    (d, d0) = [x.get_dos(energies=es, nk=6)[1] for x in (atoms, exact)]
    assert np.max(np.abs(d-d0)) < 1e-10*np.max(d0)
