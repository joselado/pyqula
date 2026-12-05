import numpy as np

from pyqula import geometry, meanfield
from pyqula.scftk.mfconstrains import remove_spinful_sector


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
