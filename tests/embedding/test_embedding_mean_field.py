"""A Hubbard mean field on the embedded cell of an infinite crystal.

The mean-field loop takes an Embedding in place of a Hamiltonian: the
interaction acts on the embedded cell only, and the rest of the crystal is
the pristine h, which enters through the selfenergy. Three things broke
this (examples/2d/embedding_scf): the loop copied h.data, which Embedding
did not have; a fast density-matrix path for Bloch Hamiltonians ran before
the embedding's own one; and Embedding.get_density_matrix returned a bare
matrix where the loop reads {(0,0,0): matrix}. A fourth one was silent:
the loop starts from get_dict(), which gave the pristine h, so a defect m
was replaced by the pristine cell on the first iteration.

The physical check is a long finite chain with U on its central site only,
at the same chemical potential: its central mean field approaches the
embedded one as the chain grows (measured at U=2: 1.4e-2, 7.4e-3, 2.3e-3
for 81, 161, 321 sites)."""
import numpy as np
import pytest

from pyqula import embedding, geometry, meanfield


def _chain():
    h = geometry.chain().get_hamiltonian()
    h.turn_spinful()
    h.add_onsite(0.3) # away from particle-hole symmetry
    return h


def _ferro_cell(h):
    mf = h.copy()
    mf.add_exchange([0., 0., 1.])
    return {(0, 0, 0): mf.get_dict()[(0, 0, 0)]}


def _embedded_scf(eb, U):
    return meanfield.hubbardscf(eb, nk=40, U=U, mf=_ferro_cell(eb.H),
            fermi=0.0, verbose=0, tol=1e-9, mix=0.5)


def test_the_embedded_cell_is_the_center_of_a_long_chain():
    U, N = 2.0, 321
    m_emb = np.array(_embedded_scf(embedding.Embedding(_chain()), U)
            .mf[(0, 0, 0)])
    g = geometry.chain().get_supercell(N)
    g.dimensionality = 0
    hf = g.get_hamiltonian()
    hf.turn_spinful()
    hf.add_onsite(0.3)
    c = N//2
    xc = g.r[c][0]
    center = lambda r: abs(r[0]-xc) < 1e-6
    mf0 = hf.copy()
    mf0.add_exchange(lambda r: [0., 0., 1.] if center(r) else [0., 0., 0.])
    s = meanfield.hubbardscf(hf, nk=1, U=lambda r: U if center(r) else 0.,
            mf=mf0.get_dict(), fermi=0.0, verbose=0, tol=1e-9, mix=0.5)
    m = s.mf[(0, 0, 0)]
    m = np.array(m.todense() if hasattr(m, "todense") else m)
    assert np.max(np.abs(m[2*c:2*c+2, 2*c:2*c+2] - m_emb)) < 5e-3


def test_the_defect_is_kept_by_the_loop():
    h = _chain()
    m = h.intra.copy()
    m[0, 0] += 0.7 # a spin-dependent defect potential
    m[1, 1] -= 0.2
    eb = embedding.Embedding(h, m=m)
    scf = _embedded_scf(eb, U=2.0)
    # the converged cell is the defect plus the mean field, not the
    # pristine cell plus the mean field, to the tolerance of the loop
    cell = np.array(scf.hamiltonian.m) - np.array(scf.mf[(0, 0, 0)])
    assert np.max(np.abs(cell - np.array(m))) < 1e-8
    # and the defect changes the answer
    clean = _embedded_scf(embedding.Embedding(h), U=2.0)
    assert np.max(np.abs(np.array(clean.mf[(0, 0, 0)])
            - np.array(scf.mf[(0, 0, 0)]))) > 1e-2


def test_density_matrix_with_ds_is_the_dictionary_the_loops_read():
    eb = embedding.Embedding(_chain())
    dm = eb.get_density_matrix()
    dd = eb.get_density_matrix(ds=[(0, 0, 0)], T=1e-7)
    assert list(dd) == [(0, 0, 0)]
    assert np.allclose(dd[(0, 0, 0)], dm)
    with pytest.raises(NotImplementedError, match="between cells"):
        eb.get_density_matrix(ds=[(0, 0, 0), (1, 0, 0)])
    with pytest.raises(NotImplementedError, match="zero temperature"):
        eb.get_density_matrix(T=0.05)
