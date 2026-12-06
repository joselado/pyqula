"""Reproductions of the bugs that the Quantum Lattice interface found in pyqula on
6 December 2026, recorded in bugs_from_quantum_lattice.md. Run from anywhere with
`python future_development/quantum_lattice_repros.py`; it uses the pyqula of this
repository. It prints PASS or FAIL per case and asserts nothing, like the other
reproduction scripts here. On 1111d72d every case prints FAIL except 3b and 6,
which print their evidence: a bulk projector with no nonzero entry, and a site
operator that is -1 on the holes. After the fixes of 6 December 2026 every case
prints PASS, and 3b and 5 print the refusal they now give."""
import os, sys, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from pyqula import geometry, specialhamiltonian, specialgeometry, specialhopping
from pyqula import islands, ribbon, dos


def run(name, f):
    try:
        out = f()
        print("PASS", name, "" if out is None else out)
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print("FAIL", name, "%s: %s [%s:%d]" % (type(e).__name__, str(e)[:100],
              tb.filename.split("pyqula/")[-1], tb.lineno))


es = np.linspace(-1, 1, 11)


def nbse2_cdw(): # 1
    specialhamiltonian.NbSe2(soc=0.0, cdw=0.1)


def kpm_sparse_projector(): # 2
    g = ribbon.bulk2ribbon(geometry.square_lattice(), n=4)
    h = g.get_hamiltonian(has_spin=False)
    h.turn_sparse()
    dos.dos(h, mode="KPM", energies=es, delta=0.2, nk=4,
            operator=h.get_operator("bulk"), write=False)


def kpm_zero_operator(): # 3
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    dos.dos(h, mode="KPM", energies=es, delta=0.2, nk=4,
            operator=h.get_operator("zposition"), write=False)


def bulk_of_two_rows(): # 3b
    g = ribbon.bulk2ribbon(geometry.square_lattice(), n=2)
    h = g.get_hamiltonian(has_spin=True)
    try: m = h.get_operator("bulk").get_matrix()
    except ValueError as e: return "refused: " + str(e)[:60]
    return "nonzero entries of the bulk projector on two rows: %d" % int((abs(m) > 0).sum())


def berry_bands_aligned_bilayer(): # 4
    g = specialgeometry.twisted_multilayer(2, rot=[0, 0]) # aligned AA bilayer
    h = g.get_hamiltonian(is_sparse=True, has_spin=False, is_multicell=True,
            mgenerator=specialhopping.twisted_matrix(ti=0.4, lambi=7.0))
    h.shift_fermi(-0.4/16.)
    kpath = h.geometry.get_default_kpath(nk=20)
    h.get_bands(operator=h.get_operator("berry"), kpath=kpath, num_bands=10)


def green_dos_island(): # 5
    g = islands.get_geometry(n=2, nedges=6, rot=0., geo=geometry.honeycomb_lattice())
    h = g.get_hamiltonian(has_spin=False)
    try: dos.dos(h, mode="Green", energies=es, delta=0.2, write=False)
    except NotImplementedError as e:
        if "mode='ED'" in str(e): return "refused: ..." + str(e)[-60:]
        raise


def nambu_site_operator(): # 6
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_swave(0.1)
    m = h.get_operator("site", index=0).get_matrix()
    d = np.real(m.diagonal())
    return "diagonal of the site-0 operator: %s" % np.round(d, 3)


def sparse_multildos_all_bands(): # 7
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.turn_sparse()
    h.get_multildos(energies=es, nk=2, delta=0.2, nrep=1, num_bands=None,
                    projection="TB")


for name, f in [("1 NbSe2 with a charge density wave", nbse2_cdw),
                ("2 KPM DOS, projector check on a sparse matrix", kpm_sparse_projector),
                ("3 KPM DOS with an operator that is zero", kpm_zero_operator),
                ("3b bulk projector of a ribbon two rows wide", bulk_of_two_rows),
                ("4 bands colored by Berry, aligned bilayer", berry_bands_aligned_bilayer),
                ("5 Green DOS of a 0d island", green_dos_island),
                ("6 site operator of a Nambu Hamiltonian", nambu_site_operator),
                ("7 multildos num_bands=None on a sparse Hamiltonian", sparse_multildos_all_bands)]:
    run(name, f)
