import numpy as np

from pyqula import geometry, meanfield
from pyqula.scftk.mfconstrains import remove_spinful_sector


def test_no_magnetism_is_enforced_with_an_intersite_interaction(tmp_path,
                                                                monkeypatch):
    """The oracle is the constraint's own claim: asking for
    constraints=["no_magnetism"] must return a state with no magnetization.

    With an intersite interaction the spin-dependent Fock term lives on the
    BONDS, not onsite, and the constraint only ever rewrote the (0,0,0)
    block of the mean-field dictionary -- so the constrained and the
    unconstrained run used to be bit-for-bit the same magnetic solution."""
    monkeypatch.chdir(tmp_path)
    g = geometry.chain()
    out = dict()
    for con in ([], ["no_magnetism"]):
        h = g.get_hamiltonian()
        scf = meanfield.Vinteraction(h, V1=3.0, filling=0.3, nk=40,
                mf="ferroZ", constraints=con, mix=0.3, tol=1e-8,
                maxiter=2000, load_mf=False, verbose=0)
        out[len(con)] = scf
    # the premise: the unconstrained solution really is magnetic, and the
    # magnetism really does sit on the bonds
    mag = out[0].hamiltonian.get_magnetization(nk=40)
    assert np.max(np.abs(mag)) > 1e-3
    bond = np.diag(np.array(out[0].mf[(1, 0, 0)])).real
    assert abs(bond[0]-bond[1]) > 1e-3
    # and the constraint has to remove it
    mag = out[1].hamiltonian.get_magnetization(nk=40)
    assert np.max(np.abs(mag)) < 1e-6


def test_bdg_mean_field_survives_the_constraint_on_every_direction():
    """Applying the constraint to every direction rewrites the electron
    block of a Nambu mean field at the BOND directions too, and the hole
    block is then rebuilt from it. With an identity removal that rebuild
    has to be the identity as well, at every direction -- otherwise the
    constraint would silently replace the hole hoppings of any BdG mean
    field it touched."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.turn_nambu()
    h.add_swave(0.1)
    h = h.get_multicell()
    mf = h.get_dict()
    out = remove_spinful_sector(h, lambda m: m)(mf) # identity removal
    assert set(out) == set(mf)
    for d in mf:
        assert np.max(np.abs(np.array(out[d])-np.array(mf[d]))) < 1e-12, d


def test_no_magnetism_removes_the_spin_of_a_bond_between_two_sites(tmp_path,
                                                                    monkeypatch):
    """The chain above has one site per cell, so its bond is the block of an
    orbital with its own image. On honeycomb the first-neighbor bond joins
    the two sites of the cell, and the constraint used to rewrite only the
    block of an orbital with itself: with V1 alone it changed nothing, and
    the constrained run stayed magnetic."""
    monkeypatch.chdir(tmp_path)
    g = geometry.honeycomb_lattice()
    out = dict()
    for con in ([], ["no_magnetism"]):
        h = g.get_hamiltonian()
        scf = meanfield.Vinteraction(h, V1=3.0, filling=0.3, nk=12,
                mf="ferroZ", constraints=con, mix=0.3, tol=1e-7,
                maxiter=2000, load_mf=False, verbose=0)
        out[len(con)] = scf
    mag = out[0].hamiltonian.get_magnetization(nk=12)
    assert np.max(np.abs(mag)) > 1e-3 # the premise: a magnet without it
    mag = out[1].hamiltonian.get_magnetization(nk=12)
    assert np.max(np.abs(mag)) < 1e-6


def _spin_blocks(m):
    """b0, bx, by, bz of every 2x2 spin block of a dense matrix"""
    m = np.asarray(m)
    n = m.shape[0]//2
    b = m.reshape(n, 2, n, 2).transpose(0, 2, 1, 3)
    b0 = (b[..., 0, 0]+b[..., 1, 1])/2
    bz = (b[..., 0, 0]-b[..., 1, 1])/2
    bx = (b[..., 0, 1]+b[..., 1, 0])/2
    by = (b[..., 1, 0]-b[..., 0, 1])/2j
    return b0, bx, by, bz


def test_spin_removers_act_on_every_block_dense_and_sparse():
    """Each remover keeps or removes the Pauli components of every 2x2
    spin block, between different orbitals included, and gives the same
    on a dense and on a sparse matrix"""
    from scipy.sparse import csr_matrix
    from pyqula.scftk import mfconstrains as M
    rng = np.random.default_rng(3)
    m = rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8))
    c0 = _spin_blocks(m)
    cases = [(M.remove_magnetism_spinful, (1, 0, 0, 0)),
             (M.remove_inplane_magnetism_spinful, (1, 0, 0, 1)),
             (M.remove_offplane_magnetism_spinful, (1, 1, 1, 0))]
    for f, keep in cases:
        dense = f(m.copy())
        sparse = f(csr_matrix(m))
        assert np.max(np.abs(np.asarray(sparse.todense())-dense)) < 1e-12
        for c, c1, k in zip(c0, _spin_blocks(dense), keep):
            assert np.max(np.abs(c1-k*c)) < 1e-12, f.__name__
