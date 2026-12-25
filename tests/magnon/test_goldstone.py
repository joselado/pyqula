"""The Goldstone theorem, which is the whole test of the TDHF magnon route.

A mean-field state that orders magnetically without spin-orbit coupling
breaks SU(2) spontaneously, so its spin response must have a mode at
exactly zero energy at Q=0: rotating every spin by the same angle costs
nothing. Time-dependent Hartree-Fock reproduces that exactly when the same
interaction generates the mean field and the kernel, so the residual
measured here is a statement about nothing but the convergence of the SCF
-- which is what makes it sharp enough to be worth asserting on.

The measurement is ||M v||, with v the spin generator written in the
electron-hole pair basis, rather than "the eigenvalue closest to zero".
The zero eigenvalue is defective (the generator and its conjugate span a
Jordan block), so it converges only as the square root of the same error:
at maxerror 1e-10 the eigenvalue sits at 4e-5 while the residual is at
2e-10. Asserting on the eigenvalue would therefore be a much weaker test.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.meanfield import VJinteraction

NK = 6  # the mean field and the magnon problem MUST share this, see below
TOL = 1e-6  # a real Goldstone mode lands 4 orders of magnitude below this


def _neel_honeycomb(nk=NK, U=3.0, tol=1e-10):
    """A Neel-ordered honeycomb Hubbard insulator, converged on the same
    mesh the magnon problem will use"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=U, filling=0.5, mf="antiferro",
                                        nk=nk, tol=tol)


def _saturated_ferromagnet(nk=NK, U=10.0):
    """A fully polarized Hubbard chain: one electron per site, an
    exchange splitting larger than the bandwidth, so the majority band is
    full and the minority one empty and the state is an insulator.

    The SCF needs a strong explicit guess to find it -- the unpolarized
    solution is also a fixed point, and mf="ferro" alone converges to that
    one. This state is a saddle rather than a minimum (at half filling in
    one dimension the ground state is the antiferromagnet, and the magnon
    energies away from Q=0 come out negative accordingly), which is fine
    for the Goldstone theorem: it applies to any stationary point of the
    mean-field problem, stable or not."""
    g = geometry.chain()
    h = g.get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 3.0])
    return h.get_mean_field_hamiltonian(U=U, filling=0.5, mf=mf, nk=nk,
                                        tol=1e-10)


def test_goldstone_of_a_hubbard_antiferromagnet():
    h = _neel_honeycomb()
    assert abs(h.get_vev("sz")[0]) > 0.1  # actually ordered
    assert h.get_goldstone_residual(nk=NK) < TOL


def test_goldstone_with_a_neighbor_shell_density_density_interaction():
    """The case the site-basis spin RPA of chitk/spinchi.py cannot do at
    all: a mean field ordered with a V1 neighbor-shell interaction
    alongside the Hubbard U. Its spin vertex there is V2K_matrix, which
    maps a spin-independent V_ij to exactly zero -- so V1 would contribute
    nothing to the magnons -- while here it enters the pair-index rung
    where it belongs and the Goldstone mode survives."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    scf = VJinteraction(h, U=3.0, V1=0.5, filling=0.5, mf="antiferro",
                         nk=NK, tol=1e-10, mix=0.3, maxiter=2000)
    hmf = scf.hamiltonian
    assert len(hmf.V) > 1  # genuinely non-onsite
    assert abs(hmf.get_vev("sz")[0]) > 0.1
    assert hmf.get_goldstone_residual(nk=NK) < TOL


def test_goldstone_of_a_saturated_ferromagnet():
    """The other extreme: no minority electrons at all, so the magnon
    problem has no de-excitation half (n2 = 0) and is an ordinary
    Hermitian eigenproblem. The Goldstone mode is then exact to machine
    precision rather than to the SCF tolerance."""
    h = _saturated_ferromagnet()
    assert abs(h.get_vev("sz")[0]) > 0.99  # fully polarized
    from pyqula.bsetk.spinflip import magnon_matrix
    p = magnon_matrix(h, Q=[0., 0., 0.], nk=NK)
    assert p.n2 == 0  # nothing to de-excite
    assert h.get_goldstone_residual(nk=NK) < 1e-12


@pytest.mark.slow
def test_goldstone_of_a_spontaneously_non_collinear_magnet():
    """The case with no collinear frame at all: the 120-degree spiral of
    the triangular-lattice Hubbard model, on a 3x3 supercell at large U.
    Its bands are not Sz eigenstates in any frame, so there is no
    spin-flip block to restrict to and the whole pair basis is used -- and
    the Goldstone theorem still has to hold, since the state breaks SU(2)
    just as completely as a collinear one does.

    The initial guess is an explicit 120-degree spiral rather than
    mf="random": a random guess also converges here, but not always to the
    non-collinear solution, and a test that silently checks a collinear
    state instead would be checking nothing new."""
    g = geometry.triangular_lattice().get_supercell([3, 3])
    h = g.get_hamiltonian()

    def spiral(r):  # 120 degrees in the xy plane, by sublattice
        ph = 2*np.pi*(r[0] + 2*r[1])/3.
        return [np.cos(ph), np.sin(ph), 0.]

    mf = h.copy()
    mf.add_exchange(spiral)
    nk, tol = 3, 1e-9  # a 9-site cell: 729 pairs already at nk=3
    hmf = h.get_mean_field_hamiltonian(U=8.0, filling=0.5, mf=mf, nk=nk,
                                        tol=tol, mix=0.2, maxiter=3000)
    m = np.array([hmf.get_vev("sx"), hmf.get_vev("sy"), hmf.get_vev("sz")]).T
    n = m/np.linalg.norm(m, axis=1)[:, None]
    assert np.min(np.linalg.norm(m, axis=1)) > 0.5  # it ordered
    assert 1 - np.min(np.abs(n@n[0])) > 0.4  # and genuinely non-collinearly
    assert hmf.get_goldstone_residual(nk=nk) < 1e-6


def test_a_loop_at_a_temperature_near_the_gap_is_refused():
    """The state of a loop at T=0.2, for a gap of about 2, is
    self-consistent with thermal occupations. The step occupations of the
    pair basis are not those, and give it an imaginary mode of 0.14 at Q=0,
    an instability that it does not have, so the excitons and the magnons
    refuse it, on every solver. At a temperature far below the gap the
    occupations are the step ones and the Goldstone mode is at zero"""
    h0 = geometry.bichain().get_hamiltonian()
    kw = dict(U=3., filling=0.5, mf="antiferro", nk=8, tol=1e-10)
    h = h0.get_mean_field_hamiltonian(T=0.03, **kw)
    assert h.get_goldstone_residual() < TOL
    h = h0.get_mean_field_hamiltonian(T=0.2, **kw)
    assert abs(h.get_vev("sz")[0]) > 0.1 # still ordered
    for f in (h.get_goldstone_residual, h.get_magnon_energies,
            lambda: h.get_exciton_energies(nk=8),
            lambda: h.get_exciton_energies(nk=8, tda=True, solver="qtt")):
        with pytest.raises(ValueError, match="T=0.2"): f()
