"""A converged Hamiltonian given as mf= is a fixed point of its own loop.

The Hubbard chain in a Zeeman field has two stable states, with the moment
along the field and against it. A restart from the upper one has to stay
there, in every loop, at the filling and at the chemical potential that this
state has, since the density matrix of the first iteration is the one of the
state itself."""
import numpy as np
import pytest

from pyqula import embedding, geometry, meanfield

_KW = dict(U=6.0, nk=20, T=1e-3, return_total_energy=True)


@pytest.fixture(scope="module")
def upper():
    """The chain, the Hamiltonian of its upper state, which has no simple
    symmetry relation to the lower one, and the energy"""
    h = geometry.chain().get_hamiltonian()
    h.add_zeeman([0., 0., 0.5])
    hmf, e = h.get_mean_field_hamiltonian(filling=0.3,
            mf=meanfield.guess(h, "ferro", fun=-3.), **_KW)
    return h, hmf, e


def _moment(h): return h.get_magnetization()[0, 2]


@pytest.mark.parametrize("method,kwargs", [
    ("get_mean_field_hamiltonian", {}),
    ("get_mean_field_hamiltonian", dict(use_jax=True)),
    ("get_combined_mean_field_hamiltonian", {}),
    ("get_combined_mean_field_hamiltonian", dict(use_jax=True))])
def test_a_restart_stays_at_the_converged_state(upper, method, kwargs):
    if kwargs: pytest.importorskip("jax")
    h, hmf, e = upper
    lower, e_lower = getattr(h, method)(filling=0.3, mf="ferro", **_KW)
    assert _moment(lower) < -0.4 and e_lower < e - 0.1 # the premise
    f = getattr(h, method)
    h1, e1 = f(filling=0.3, mf=hmf, **_KW, **kwargs)
    h2, e2 = f(fermi=hmf.fermi, mf=hmf, **_KW, **kwargs)
    h3, e3 = f(fermi=hmf.fermi, mf=h2, **_KW, **kwargs)
    for hi in (h1, h2, h3): assert abs(_moment(hi) - _moment(hmf)) < 1e-3
    assert abs(e1 - e) < 1e-4 and abs(e3 - e2) < 1e-4


def test_a_restart_of_an_embedded_cell_stays_at_the_converged_state():
    h = geometry.chain().get_hamiltonian()
    h.add_zeeman([0., 0., 0.1])
    eb = embedding.Embedding(h)
    def run(mf): return meanfield.hubbardscf(eb, U=8., fermi=1.5, mf=mf,
            tol=1e-7, verbose=0)
    s = run({(0, 0, 0): np.diag([0., 5.])})
    m = np.real(np.diag(s.dm[(0, 0, 0)]))
    assert m[0] - m[1] > 0.4 # against the field, the premise
    s1 = run(s.hamiltonian)
    assert s1.iterations == 0
    assert np.max(np.abs(s1.dm[(0, 0, 0)] - s.dm[(0, 0, 0)])) < 1e-5


def test_a_restart_on_top_of_another_loop_stays_at_the_converged_state():
    """The Hamiltonian of the second loop is the output of a first one, so it
    is measured from a Fermi level already, and the chemical potential of the
    second loop is not a part of its mean field"""
    h = geometry.chain().get_hamiltonian()
    h.add_zeeman([0., 0., 0.3])
    h1 = h.get_mean_field_hamiltonian(V1=0.2, filling=0.3, nk=20, T=1e-3)
    def run(mf): return h1.get_mean_field_hamiltonian(fermi=1.0, mf=mf, **_KW)
    h2, e2 = run(meanfield.guess(h1, "ferro", fun=-3.))
    lower, e_lower = run("ferro")
    assert _moment(lower) < -0.4 and e_lower < e2 - 0.1 # the premise
    h3, e3 = run(h2)
    assert abs(_moment(h3) - _moment(h2)) < 1e-3 and abs(e3 - e2) < 1e-4
