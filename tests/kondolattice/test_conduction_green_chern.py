"""The Chern number of the conduction electrons of a Kondo lattice mean
field from their own Green's function, G_cc^-1 = z - H_cc - V (z - H_ff)^-1
V^dag (topologytk.greenwinding.projected_ginv). The f level is a pole of
the self-energy and a zero of G_cc; its bands are flat, with no Chern
number, so a window up to a gap of the hybridized bands gives the Chern
number of the bands below it, and the count of poles minus zeros there is
the number of bands below minus the f states below."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.topologytk import greenwinding as gw
from pyqula.topologytk.plaquette import chern_from_states


@pytest.mark.parametrize("t2", [0.2, -0.2])
def test_conduction_green_function_of_the_kondo_lattice(t2):
    """Honeycomb Kondo lattice with a Haldane term t2, J=4, half filling
    (examples/kondolattice/moment_magnon_chern). Measured at E=-1.861 and
    1.861, the gaps below and above the f level: the winding is
    2*sign(t2) within 1e-5 at nq=nz=12, equal to the plaquette sum of the
    occupied hybridized bands, and the count is 2 at both energies (2 bands
    below the first, 6 bands minus the 4 f states below the second). At
    the f level itself, E=0, the self-energy has a pole and G_cc has no
    topological Hamiltonian."""
    hc = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    hc.add_haldane(t2)
    h = KondoLatticeHamiltonian(hc)
    h2 = h.get_mean_field_hamiltonian(J=4.0, filling=0.5, nk=12,
                                      mf=([1.0+0j]*2, [0.0]*2))
    r = h2.geometry.r
    zc = np.min(r[:, 2]) # the conduction sites, below the moments
    cs = [i for i in range(len(r)) if abs(r[i, 2] - zc) < 1e-6]
    a = sorted([2*i for i in cs] + [2*i + 1 for i in cs]) # with the spin
    hk = h2.get_hk_gen()
    ginv, dg = gw.projected_ginv(h2, a)
    for (E, nocc) in [(-1.861, 2), (1.861, 6)]:
        ch = chern_from_states(
            lambda q: np.linalg.eigh(np.asarray(hk(q)))[1].T[:nocc], nq=12)
        assert abs(ch - 2.*np.sign(t2)) < 1e-8
        out = gw.window_chern(ginv, [-4.5, E], nq=12, nz=12, batched=True,
                              dginv_dz=dg, full_output=True)
        assert abs(out.chern - ch) < 1e-3
        assert np.max(np.abs(out.count - 2.)) < 1e-6
        th = gw.topological_hamiltonian_chern(ginv, E, nq=12, batched=True)
        assert abs(th - ch) < 1e-8
    with pytest.raises(ValueError, match="pole"):
        gw.topological_hamiltonian_chern(ginv, 0., nq=4, batched=True)
