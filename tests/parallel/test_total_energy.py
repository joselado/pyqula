import numpy as np

from pyqula import geometry, algebra
from pyqula.spectrum import total_energy


def test_total_energy_mesh_matches_serial_reference():
    """total_energy's default (mesh, dense, no KPM/num_bands) case is now
    batched through numba prange; check it still agrees with the plain
    per-kpoint loop it replaced."""
    from pyqula.klist import kmesh
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    nk = 6
    new = total_energy(h, nk=nk, mode="mesh")

    f = h.get_hk_gen()
    kp = kmesh(h.dimensionality, nk=nk)
    old = np.mean([np.sum(algebra.eigvalsh(f(k))[algebra.eigvalsh(f(k)) < 0.0]) for k in kp])
    assert abs(new - old) < 1e-8


def test_total_energy_of_a_few_bands_follows_the_fermi_energy():
    """With nbands the energy is the sum of the nbands levels just below the
    Fermi energy. They were taken from the states nearest to zero, so with
    the Fermi energy at -1 on a chain of 40 sites the sum was -1.52 against
    -4.98: the 16 states nearest to zero hold too few of the states below
    it."""
    g = geometry.chain().get_supercell(40)
    h = g.get_hamiltonian(has_spin=False)
    h.turn_sparse()
    (nbands, fermi) = (4, -1.0)
    ks = [[(i + 0.5) / 10, 0., 0.] for i in range(10)]
    f = h.get_hk_gen()
    ref = []
    for k in ks:
        es = np.linalg.eigvalsh(algebra.todense(f(k)))
        ref.append(np.sum(es[es < fermi][-nbands:]))
    out = total_energy(h, nbands=nbands, kp=ks, fermi=fermi)
    assert abs(out - np.mean(ref)) < 1e-8
