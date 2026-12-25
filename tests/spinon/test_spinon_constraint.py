import numpy as np
import pytest

from pyqula import geometry
from pyqula.spinon import SpinonHamiltonian

# SpinonHamiltonian implements Abrikosov-pseudofermion mean-field theory for
# a spin-1/2 Heisenberg model (Savary & Balents, arXiv:1601.03742, Sec. 4):
# the local constraint <n_i>=1 (exactly one auxiliary fermion per site) must
# hold at EVERY site, enforced via VJinteraction's per-site `filling` array
# path (scftk.spinspin._run_anisotropic_scf) -- these tests check
# that guarantee end to end through the class, not just the lower-level SCF
# machinery (already covered by tests/scf/test_vjinteraction_local_filling.py).


def test_local_occupation_is_one_everywhere_nonuniform_supercell():
    """A 2-site chain supercell: unlike the uniform case above, a generic
    random SCF seed has no reason to keep the two sites equivalent, so this
    checks the constraint is enforced independently at every site, not just
    on lattice average."""
    np.random.seed(0) # see the uniform-chain test above for why
    g = geometry.chain().get_supercell(2)
    h = SpinonHamiltonian(g)
    h2 = h.get_mean_field_hamiltonian(J1=1.0, nk=24, mix=0.3,
            tol=1e-5, maxiter=2000)
    assert h2 is not None, "SCF did not converge"
    assert len(h2.local_occupation) == 2
    assert np.allclose(h2.local_occupation, 1.0, atol=1e-3), h2.local_occupation


def _run_chain(seed, J1, tol=1e-6):
    """Shared helper: converged (Hamiltonian, total_energy/site) for the
    1-site-unit-cell chain -- translationally uniform, so it has a unique
    self-consistent RVB solution (see test_energy_scales_linearly_with_J's
    docstring for why this matters and why the frustrated/triangular case
    is deliberately NOT used in these tests). return_total_energy=True is
    required here, not h2.get_total_energy(): that method alone is just the
    sum of occupied spinon-band energies, missing the Hartree-Fock
    double-counting (and lambda grand-potential) correction
    _run_anisotropic_scf's own scf.total_energy already includes -- using
    it directly would silently double-count the interaction."""
    g = geometry.chain()
    np.random.seed(seed)
    h = SpinonHamiltonian(g)
    # mix=0.1, not the 0.3 used by the tests above: at 0.3 the iteration
    # settles into a limit cycle for some starting guesses (seed 2 among
    # them) and never meets tol, however many iterations it is given.
    # That is the mixing, not the physics -- the same seed converges to the
    # same energy as every other one at 0.1.
    h2, etot = h.get_mean_field_hamiltonian(J1=J1, nk=24, mix=0.1,
            tol=tol, maxiter=4000, return_total_energy=True)
    assert h2 is not None, "SCF did not converge"
    return h2, etot/len(g.r)


def test_energy_per_site_independent_of_scf_seed():
    """The converged ground-state energy per site (a physical observable)
    must not depend on the random mean-field guess used to seed the SCF
    loop -- the same invariant this repo's other SCF tests check (see
    CLAUDE.md), applied here to the RVB spinon mean field. Only exercised on
    the chain (a unique self-consistent solution) -- a frustrated lattice
    (e.g. triangular) can have several distinct self-consistent parton
    ansatze (different flux sectors) at the same J, so a random seed
    landing on different ones is expected physics, not a bug (Savary &
    Balents, arXiv:1601.03742, Sec. 4.1: "it is not possible to search for
    all possible self-consistent mean field solutions... calculations are
    usually carried out by assuming a particular decoupling scheme")."""
    es = [_run_chain(seed, J1=1.0)[1] for seed in range(4)]
    assert np.allclose(es, es[0], atol=1e-3), es


def test_filling_kwarg_cannot_be_overridden():
    """The auxiliary-fermion representation is only physically valid at
    exactly one fermion per site -- filling= is not a free SCF parameter
    here, unlike for a plain get_mean_field_hamiltonian call."""
    g = geometry.chain()
    h = SpinonHamiltonian(g)
    with pytest.raises(ValueError):
        h.get_mean_field_hamiltonian(J1=1.0, filling=0.3)


def test_restart_goes_on_the_lattice_and_not_on_the_converged_state():
    """The spinons have no hopping of their own, so the hopping of the
    converged state is the field of the loop, and a second loop on that
    state would double it. It is refused, and the restart on the lattice
    from the converged state is a fixed point"""
    h = SpinonHamiltonian(geometry.chain())
    kw = dict(J1=1.0, nk=24, tol=1e-7, maxiter=2000)
    def hopping(h):
        return abs(h.get_multihopping().get_dict()[(1, 0, 0)][0, 0])
    np.random.seed(1)
    h2 = h.get_mean_field_hamiltonian(**kw)
    assert hopping(h2) > 0.2
    h3 = h.get_mean_field_hamiltonian(mf=h2, **kw)
    assert abs(hopping(h3) - hopping(h2)) < 1e-6
    with pytest.raises(ValueError, match="converged"):
        h2.get_mean_field_hamiltonian(mf=h2, **kw)
