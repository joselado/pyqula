"""A Hubbard mean field on the embedded cell of an infinite crystal.

The mean-field loop takes an Embedding in place of a Hamiltonian: the
interaction acts on the embedded cell only, and the rest of the crystal is
the pristine h, which enters through the selfenergy. Three things broke
this (examples/2d/embedding_scf): the loop copied h.data, which Embedding
did not have; a fast density-matrix path for Bloch Hamiltonians ran before
the embedding's own one; and Embedding.get_density_matrix returned a bare
matrix where the loop reads {(0,0,0): matrix}. A fourth one was silent:
the loop starts from get_dict(), which gave the pristine h, so a defect m
was replaced by the pristine cell on the first iteration.

The physical check is a long finite chain with U on its central site only,
at the same chemical potential: its central mean field approaches the
embedded one as the chain grows (measured at U=2: 1.4e-2, 7.4e-3, 2.3e-3
for 81, 161, 321 sites)."""
import numpy as np
import pytest

from pyqula import embedding, geometry, meanfield


def _chain():
    h = geometry.chain().get_hamiltonian()
    h.turn_spinful()
    h.add_onsite(0.3) # away from particle-hole symmetry
    return h


def _ferro_cell(h):
    mf = h.copy()
    mf.add_exchange([0., 0., 1.])
    return {(0, 0, 0): mf.get_dict()[(0, 0, 0)]}


def _embedded_scf(eb, U):
    return meanfield.hubbardscf(eb, nk=40, U=U, mf=_ferro_cell(eb.H),
            fermi=0.0, verbose=0, tol=1e-9, mix=0.5)


def test_the_embedded_cell_is_the_center_of_a_long_chain():
    U, N = 2.0, 321
    m_emb = np.array(_embedded_scf(embedding.Embedding(_chain()), U)
            .mf[(0, 0, 0)])
    g = geometry.chain().get_supercell(N)
    g.dimensionality = 0
    hf = g.get_hamiltonian()
    hf.turn_spinful()
    hf.add_onsite(0.3)
    c = N//2
    xc = g.r[c][0]
    center = lambda r: abs(r[0]-xc) < 1e-6
    mf0 = hf.copy()
    mf0.add_exchange(lambda r: [0., 0., 1.] if center(r) else [0., 0., 0.])
    s = meanfield.hubbardscf(hf, nk=1, U=lambda r: U if center(r) else 0.,
            mf=mf0.get_dict(), fermi=0.0, verbose=0, tol=1e-9, mix=0.5)
    m = s.mf[(0, 0, 0)]
    m = np.array(m.todense() if hasattr(m, "todense") else m)
    assert np.max(np.abs(m[2*c:2*c+2, 2*c:2*c+2] - m_emb)) < 5e-3


def test_the_defect_is_kept_by_the_loop():
    h = _chain()
    m = h.intra.copy()
    m[0, 0] += 0.7 # a spin-dependent defect potential
    m[1, 1] -= 0.2
    eb = embedding.Embedding(h, m=m)
    scf = _embedded_scf(eb, U=2.0)
    # the converged cell is the defect plus the mean field, not the
    # pristine cell plus the mean field, to the tolerance of the loop
    cell = np.array(scf.hamiltonian.m) - np.array(scf.mf[(0, 0, 0)])
    assert np.max(np.abs(cell - np.array(m))) < 1e-8
    # and the defect changes the answer
    clean = _embedded_scf(embedding.Embedding(h), U=2.0)
    assert np.max(np.abs(np.array(clean.mf[(0, 0, 0)])
            - np.array(scf.mf[(0, 0, 0)]))) > 1e-2


def test_the_chemical_potential_moves_the_crystal_and_the_defect():
    """A loop at the chemical potential mu is the loop at zero of the
    crystal and the defect both moved by -mu. Without interaction the
    occupation of the defect site is the integral of -Im G/pi with
    G = g/(1 - V g) and g = -i/sqrt(4 - E^2) the one of the chain, 0.397546
    per spin for V = 0.8 at mu = 0.6"""
    mu, V = 0.6, 0.8
    h = geometry.chain().get_hamiltonian(has_spin=True)
    hd = h.copy()
    hd.add_onsite(V)
    eb = embedding.Embedding(h, m=hd)
    zero = {(0, 0, 0): np.zeros((2, 2))}
    s = meanfield.hubbardscf(eb, U=0., mf=zero, fermi=mu, tol=1e-6, verbose=0)
    assert np.max(np.abs(np.diag(s.dm[(0, 0, 0)]) - 0.397546)) < 1e-4
    # with an interaction, against the shifted Hamiltonians
    h0, hd0 = h.copy(), hd.copy()
    h0.shift_fermi(-mu)
    hd0.shift_fermi(-mu)
    guess = {(0, 0, 0): np.diag([0.1, -0.1])}
    s1 = meanfield.hubbardscf(eb, U=1., mf=guess, fermi=mu, tol=1e-7,
            verbose=0)
    s0 = meanfield.hubbardscf(embedding.Embedding(h0, m=hd0), U=1., mf=guess,
            fermi=0., tol=1e-7, verbose=0)
    assert np.max(np.abs(s1.dm[(0, 0, 0)] - s0.dm[(0, 0, 0)])) < 1e-6


def test_a_magnetic_impurity_in_a_superconductor_is_self_consistent():
    """The loop of an embedded cell of a superconductor returns a fixed
    point: the density matrix of a new embedding with the defect plus the
    converged mean field is the one of the loop. The condensate is the one
    of the crystal, whatever the pairing of the embedded cell"""
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    hd = geometry.chain().get_hamiltonian()
    hd.add_exchange([0., 0., 0.5])
    hd.setup_nambu_spinor() # no pairing on the impurity
    s = meanfield.hubbardscf(embedding.Embedding(h, m=hd), U=0.5, fermi=0.,
            mf={(0, 0, 0): np.zeros((4, 4))}, tol=1e-6, verbose=0,
            compute_anomalous=False)
    new = embedding.Embedding(h, m=np.array(hd.intra) + s.mf[(0, 0, 0)])
    dm = new.get_density_matrix()
    assert np.max(np.abs(dm - s.dm[(0, 0, 0)])) < 1e-5
    assert s.hamiltonian.condensate


@pytest.mark.parametrize("nambu", [False, True])
def test_a_filling_of_an_embedded_cell_is_refused(nambu):
    """The infinite crystal sets the Fermi level, so a filling would give
    the state of the isolated cell"""
    h = _chain()
    if nambu: h.setup_nambu_spinor()
    with pytest.raises(ValueError, match="fermi="):
        meanfield.hubbardscf(embedding.Embedding(h), U=1., verbose=0)


def test_the_mean_field_of_a_system_with_a_boundary_selfenergy():
    """The loop of a finite system on a lead ends at a fixed point: its
    density matrix is the one of the system with the converged mean field
    in it, at the chemical potential mu, where the selfenergy of the lead
    is taken at the energy counted from mu"""
    mu = 0.4
    f = lambda z: 0.8j/(z-0.5+0.6j) # -i f(z), a level coupled to the ends
    g = geometry.chain().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    guess = {(0, 0, 0): np.diag([0.2, -0.2]*4)}
    s = meanfield.hubbardscf(embedding.Embedding(h, selfenergy=f), U=1.5,
            fermi=mu, mf=guess, tol=1e-7, verbose=0)
    hm = h.copy()
    hm.intra = hm.intra + s.mf[(0, 0, 0)] - mu*np.identity(8)
    dm = embedding.Embedding(hm, selfenergy=lambda z: f(z+mu)
            ).get_density_matrix()
    assert np.max(np.abs(s.mf[(0, 0, 0)])) > 0.1
    assert np.max(np.abs(dm - s.dm[(0, 0, 0)])) < 1e-5


def test_an_embedded_cell_has_no_total_energy():
    """The double counting alone would put the state without a moment below
    the one with it, -U/4 = -1.25 against -0.80 for U=5, while in a ring of
    202 sites the one with the moment is lower by 0.047. So the loop gives
    the state and no energy"""
    U = 5.
    h = geometry.chain().get_hamiltonian()
    m = np.array(h.intra) - U/2.*np.identity(2)
    s = meanfield.hubbardscf(embedding.Embedding(h, m=m), U=U, fermi=0.,
            mf={(0, 0, 0): np.diag([1., 4.])}, tol=1e-6, verbose=0)
    assert np.max(np.abs(np.diag(s.dm[(0, 0, 0)]) - [0.8, 0.2])) < 1e-3
    assert s.total_energy is None
    with pytest.raises(NotImplementedError, match="total energy"):
        s.hamiltonian.get_total_energy()


@pytest.mark.parametrize("nambu", [False, True])
def test_the_loop_of_a_cluster_is_the_one_of_its_levels(nambu):
    """An embedded cluster that is almost decoupled from its environment, a
    selfenergy of 1e-9, has the state of the isolated cluster. The loop of
    the first one reads the contour integral of the Green's function, and
    the loop of the second one the eigenstates. With V, J and a guess given
    by its name, without and with a pairing"""
    g = geometry.chain().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(-1.2)
    if nambu:
        h.add_swave(0.2)
        kw = dict(U=-2., mf="swave", fermi=-0.1)
    else: kw = dict(U=3., V1=0.4, J1=0.5, mf="ferroX", fermi=0.1)
    kw.update(nk=1, tol=1e-6)
    ref = meanfield.VJinteraction(h, **kw).mf[(0, 0, 0)]
    mf = meanfield.VJinteraction(embedding.Embedding(h, selfenergy=1e-9),
            **kw).mf[(0, 0, 0)]
    assert np.max(np.abs(ref)) > 0.5
    assert np.max(np.abs(np.array(mf) - np.array(ref))) < 1e-5


def test_a_bond_order_that_the_embedded_cell_cannot_have_is_refused():
    """The guess of a Kekule order lives on the bonds between cells of the
    honeycomb lattice, and a cell embedded alone has none of them. A zero
    guess would give the state without the order as a converged one"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(ValueError, match="zero"):
        meanfield.VJinteraction(embedding.Embedding(h), V1=1., fermi=0.,
                mf="kekule")


def test_a_defect_that_changes_the_bonds_between_cells_is_refused():
    """Only the matrix of one cell is embedded, so a weak bond of the defect
    to the next cell would give the pristine crystal"""
    h = geometry.chain().get_hamiltonian()
    hd = geometry.chain().get_hamiltonian(tij=[0.5])
    with pytest.raises(ValueError):
        embedding.Embedding(h, m=hd)
