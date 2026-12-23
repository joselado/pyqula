import numpy as np

from pyqula import geometry
from pyqula import ldos

# multi_ldos_tb accumulated the Lorentzian-weighted density over every
# eigenstate of every k-point and divided only by pi, never by the number
# of k-points, so every MULTILDOS/LDOS_*.OUT map was nk^dim times the
# physical LDOS; the DOS.OUT written into the same directory by the same
# call went through calculate_dos raw, so it was a further factor of pi
# off. The two quantities written side by side therefore disagreed with
# each other by exactly pi.
#
# Nothing here is a recorded number. Both assertions are against another
# routine of this library that computes the same quantity on the same
# k-mesh: h.get_ldos (which averages over k and divides by pi in
# ldoswaves.ldos_waves_jit) and h.get_dos (which does the same in
# dos.dos_kmesh).

E = 0.4
DELTA = 0.05
NK = 12


def _h():
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)


def _written_map(e):
    return np.atleast_2d(np.genfromtxt("MULTILDOS/LDOS_"+str(e)+"_.OUT"))[:,2]


def test_the_written_map_is_the_ldos_at_that_energy(tmp_path, monkeypatch):
    """Same energy, same delta, same klist.kmesh -- so this is an exact
    identity, not a statistical one. The supercell is a sparse
    Hamiltonian of 32 states, and its map holds every state too."""
    monkeypatch.chdir(tmp_path)
    for (h, nk) in [(_h(), NK), (_h().get_supercell(4), 3)]:
        ref = np.array(h.get_ldos(e=E, delta=DELTA, mode="arpack", nk=nk,
                                  nrep=1, write=False)[2])
        h.get_multildos(energies=np.array([E]), delta=DELTA, nrep=1, nk=nk)
        assert np.max(np.abs(_written_map(E)-ref)) < 1e-10*np.max(np.abs(ref))


def test_the_map_and_the_dos_agree_with_each_other(tmp_path, monkeypatch):
    """The headline of the finding: summing the LDOS map over the sites of
    the unit cell is the total DOS, so the two files written into the same
    directory by one call have to agree where their grids meet. They were
    a factor of pi apart."""
    monkeypatch.chdir(tmp_path)
    h = _h()
    energies = np.linspace(-1.0, 1.0, 10)
    h.get_multildos(energies=energies, delta=DELTA, nrep=1, nk=NK)
    out = np.genfromtxt("MULTILDOS/DOS.OUT").T
    for e in energies:
        total = np.sum(_written_map(e))  # LDOS summed over the cell
        ie = np.argmin(np.abs(out[0]-e))
        assert abs(total-out[1][ie]) < 1e-8*abs(total)
