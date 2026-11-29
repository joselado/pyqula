"""Embedding.get_kappa, the ratio of the superconducting to the normal
power law of the probe conductance, against LocalProbe.get_kappa.

The normal probe used to read the Green's function of the superconducting
embedding, so the ratio was 1 in every state."""
import numpy as np

from pyqula import geometry, embedding
from pyqula.transporttk.localprobe import LocalProbe


def test_no_defect_agrees_with_localprobe():
    """Without a defect, the embedded chain is the pristine chain, so the
    two routes compute the same ratio"""
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    eb = embedding.Embedding(h, m=h.copy())
    (x, y, ks) = eb.get_kappa(T=0.02, delta=1e-3, write=False)
    k0 = LocalProbe(h, T=0.02, delta=1e-3).get_kappa()
    assert abs(k0 - 1.) > 1e-2 # the superconducting chain is not normal
    assert np.allclose(ks, k0, rtol=1e-6)


def test_normal_chain_gives_one():
    """Without pairing the two probes are the same, so the ratio is 1"""
    h = geometry.chain().get_hamiltonian()
    h.setup_nambu_spinor()
    eb = embedding.Embedding(h, m=h.copy())
    (x, y, ks) = eb.get_kappa(T=0.02, delta=1e-3, write=False)
    assert np.allclose(ks, 1., atol=1e-6)


def test_a_supercell_gives_the_same_ratio():
    """With nsuper=2 every cell of the pristine chain is the unit cell,
    so each one gives the ratio of LocalProbe. The k-sum of the supercell
    gave 1.124 against 1.107 at delta=1e-3 (bug_audit_9.md #78)"""
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    eb = embedding.Embedding(h, m=h.copy())
    (x, y, ks) = eb.get_kappa(T=0.02, delta=1e-3, nsuper=2, write=False)
    k0 = LocalProbe(h, T=0.02, delta=1e-3).get_kappa()
    assert len(ks) == 2
    assert np.allclose(ks, k0, rtol=1e-6)
