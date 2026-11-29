"""auto_split_clusters=True is built for the default trial vectors of a
non-Nambu Hamiltonian only. With trial_vectors= or a Nambu Hamiltonian the
split used to be skipped without a word, so the option was silently
ignored; both combinations now raise NotImplementedError, as the
combination with disentanglement does. The split itself, with the
default trial vectors, is tested in test_wigner_seitz_hoppings.py."""
import numpy as np
import pytest
from pyqula import geometry


def test_auto_split_clusters_with_trial_vectors_not_implemented():
    h = geometry.ladder().get_hamiltonian(has_spin=False)
    with pytest.raises(NotImplementedError, match="trial_vectors"):
        h.get_wannier_hamiltonian(bands=[0, 1], nk=8, auto_split_clusters=True,
                                  trial_vectors=np.eye(2))


def test_auto_split_clusters_with_nambu_not_implemented():
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0., 0., 0.1])
    h.add_swave(0.2)
    with pytest.raises(NotImplementedError, match="has_eh"):
        h.get_wannier_hamiltonian(bands=[0, 3], nk=8, auto_split_clusters=True)

