"""The constraint "time_reversal", the average of the mean field with its
time-reversed copy, i s_y K for a spinful mean field and K for a spinless
one (future_development/mean_field_survey.md).

The oracles are independent of the projection itself: Kramers pairs in the
Bloch spectrum of the projected mean field, the Pauli components of every
spin block, and the moment of a self-consistent run."""
import numpy as np

from pyqula import geometry, meanfield
from pyqula.scftk import mfconstrains
from pyqula.superconductivity import time_reversal


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def _random_mean_field(n, seed):
    """A random mean field on a 2D lattice, with the hopping at -R the
    Hermitian conjugate of the one at R"""
    rng = np.random.default_rng(seed)
    def rand(): return rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    m0 = rand()
    mf = {(0, 0, 0): m0 + m0.conj().T}
    for d in [(1, 0, 0), (0, 1, 0), (1, -1, 0)]:
        m = rand()
        mf[d] = m
        mf[tuple(-x for x in d)] = m.conj().T
    return mf


def _hamiltonian(has_spin):
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)


def _project(mf, h):
    return mfconstrains.enforce_constrains({d: m.copy() for d, m in mf.items()},
            h, ["time_reversal"])


def _bloch(mf, k):
    return sum(m*np.exp(2j*np.pi*np.dot(k, d)) for d, m in mf.items())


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


def test_the_projected_bloch_hamiltonian_has_kramers_pairs():
    """A spinful mean field with time reversal has E(k) = E(-k) and, at a
    time-reversal invariant momentum, every level twice; a spinless one
    has E(k) = E(-k)"""
    k = np.array([0.13, 0.31, 0.])
    for has_spin in [True, False]:
        h = _hamiltonian(has_spin)
        mf = _random_mean_field(4 if has_spin else 2, seed=3)
        p = {d: _dense(m) for d, m in _project(mf, h).items()}
        ek = np.linalg.eigvalsh(_bloch(p, k))
        emk = np.linalg.eigvalsh(_bloch(p, -k))
        assert np.max(np.abs(ek - emk)) < 1e-12
        # the random mean field itself has no such symmetry
        assert np.max(np.abs(np.linalg.eigvalsh(_bloch(mf, k))
                - np.linalg.eigvalsh(_bloch(mf, -k)))) > 1e-2
        if has_spin:
            for kk in [np.zeros(3), np.array([0.5, 0., 0.])]:
                e = np.linalg.eigvalsh(_bloch(p, kk))
                assert np.max(np.abs(e[0::2] - e[1::2])) < 1e-12


def test_the_magnet_of_the_record_loses_its_moment(tmp_path, monkeypatch):
    """Honeycomb with real hoppings, V1=3, filling 0.3, nk=12 and a
    ferromagnetic guess: without the constraint the state is a magnet,
    so the constraint changes a magnetic state; with it the moment is
    below 1e-6 and no bond holds an imaginary spin-independent term.
    Keeping Im(b) of every spin component and Im(b0) as well ended at a
    moment of 2.78e-3 (future_development/overnight_2026_12_01.md)"""
    monkeypatch.chdir(tmp_path)
    out = dict()
    for con in ([], ["time_reversal"]):
        h = _hamiltonian(True)
        out[len(con)] = meanfield.Vinteraction(h, V1=3.0, filling=0.3,
                nk=12, mf="ferroZ", constraints=con, mix=0.3, tol=1e-7,
                maxiter=2000, load_mf=False, verbose=0, write=False)
    free, tr = out[0], out[1]
    assert np.max(np.abs(free.hamiltonian.get_magnetization(nk=12))) > 1e-3
    p = _project({d: _dense(m) for d, m in free.mf.items()},
            _hamiltonian(True))
    assert max(np.max(np.abs(_dense(p[d]) - _dense(free.mf[d])))
            for d in p) > 1e-3
    assert tr.converged
    assert np.max(np.abs(tr.hamiltonian.get_magnetization(nk=12))) < 1e-6
    for m in tr.hamiltonian.get_dict().values():
        assert np.max(np.abs(_spin_blocks(_dense(m))[0].imag)) < 1e-12
