import numpy as np

from pyqula import geometry
from pyqula import embedding


def test_supercell_onsite_is_physically_consistent_with_plain_defect():
    """A single-cell defect embedded through the plain (same-shape) method,
    with the periodic embedding built at nsuper=N, should describe the same
    physical system as giving that same defect pre-placed in the central
    cell of an N x N supercell onsite matrix and going through the
    nsuper=N shortcut -- so the two must give the same DOS, even though
    they take different numerical code paths (the supercell Green's
    function of the unit cell vs. the Green's function of the supercell),
    both integrated over k adaptively, the default of a 2d embedding."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)

    nsuper = 2
    defect = h.intra.copy()
    defect[0, 0] = 5.0
    ms_defective = embedding.onsite_defective_central(h, defect, nsuper)

    eb_ref = embedding.Embedding(h, m=defect)
    eb_new = embedding.Embedding(h, m=ms_defective, nsuper=nsuper)

    dos_ref = eb_ref.get_dos(energy=0.3, delta=1e-2, nsuper=nsuper)
    dos_new = eb_new.get_dos(energy=0.3, delta=1e-2, nsuper=1)

    assert np.isclose(dos_ref, dos_new, atol=2e-2)
