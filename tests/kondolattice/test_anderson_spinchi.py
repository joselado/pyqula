"""Spin susceptibility of the slave-rotor mean field of the Anderson
lattice (kondotk/spinonchi.py): the bubble of the spinons and the
conduction electrons, its zero-frequency weight and its widths."""
import numpy as np
from scipy.special import expit

from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondotk import spinonchi
from pyqula.chitk import localspinchi


def open_chain(L, **kwargs):
    g = geometry.chain().get_supercell(L)
    g.dimensionality = 0
    h = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    return h.get_mean_field_hamiltonian(**kwargs)


def test_static_response_is_the_derivative_of_the_magnetization():
    """An open chain with one hole has a spinon level with one fermion at
    the Fermi level, a free moment. The isothermal static response,
    chi(0) - C/T with the Curie weight C returned apart, is the derivative
    of the magnetization of every orbital in a Zeeman field on another,
    at the chemical potential of the loop. With C in chi as a Lorentzian,
    the default, chi is the bubble of chitk.localspinchi, a second code
    path, and chi^{+-} = 2 chi^zz."""
    L = 4
    h2 = open_chain(L, U=4.0, V=1.0, electrons=2*L - 1, T=5e-3)
    T = h2.temperature
    es, chi, C = h2.get_moment_spinchi(energies=[0.0], component="zz",
            orbitals="both", delta=1e-7, curie=True)
    assert np.max(np.abs(C)) > 1e-2 # the free moment is there
    sites = spinonchi._selected_sites(h2._kondo_pairs, None, "both")
    H = np.array(h2.get_hk_gen()([0., 0., 0.]))
    def moments(B, j):
        m = H.copy()
        m[2*j, 2*j] += B/2.
        m[2*j+1, 2*j+1] -= B/2.
        e, u = np.linalg.eigh(m)
        rho = (u*expit(-e/T))@np.conjugate(u).T
        return np.array([(rho[2*i, 2*i] - rho[2*i+1, 2*i+1]).real/2.
                for i in sites])
    dB = 1e-5
    fd = np.array([(moments(dB, j) - moments(-dB, j))/(2*dB)
            for j in sites]).T
    assert np.max(np.abs(chi[0] - C/T - fd)) < 1e-6*np.max(np.abs(fd))
    ws = np.linspace(-1.0, 3.0, 9)
    es, chi = h2.get_moment_spinchi(energies=ws, component="zz",
            orbitals="both", delta=0.05)
    M = len(sites)
    ref = localspinchi.bare_spin_chi(h2, energies=ws, delta=0.05, T=T,
            sites=sites)[1][:, 2*M:, 2*M:]
    assert np.max(np.abs(chi - ref)) < 1e-10
    es, chip = h2.get_moment_spinchi(energies=ws, component="+-",
            orbitals="both", delta=0.05)
    assert np.max(np.abs(chip - 2*chi)) < 1e-10


def test_periodic_response_in_a_tilted_field():
    """A chain in a Zeeman field along a generic direction mixes the two
    spins, so the bubble takes the whole spinful matrix. At q = 0 the
    isothermal static response between the f and the conduction orbital
    of the cell, chi(0) - C/T, with C the weight of the bands at the Fermi
    level, is the derivative of the magnetization per cell in a field on
    one orbital of every cell, on the same k-mesh. chi^{+-} is built from
    the responses of S_x and S_y, which fixes the order of the indices and
    of S^+ and S^-."""
    h = AndersonLatticeHamiltonian(geometry.chain().get_hamiltonian(
            has_spin=True))
    h.add_zeeman([0.06, 0.03, 0.05])
    h2 = h.get_mean_field_hamiltonian(U=3.0, V=1.0, electrons=1.8, nk=20,
            T=1e-2)
    T, nk = h2.temperature, 12
    sites = spinonchi._selected_sites(h2._kondo_pairs, None, "both")
    hk = h2.get_hk_gen()
    Hs = [np.array(hk(k)) for k in h2.geometry.get_kmesh(nk=nk)]
    sig = [np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]),
            np.diag([1., -1.])]
    def moments(B, j, b): # <S^a_i> per cell with B S^b on the orbital j
        out = np.zeros((3, len(sites)))
        for H in Hs:
            m = H.copy()
            m[2*j:2*j+2, 2*j:2*j+2] += B*sig[b]/2.
            e, u = np.linalg.eigh(m)
            rho = (u*expit(-e/T))@np.conjugate(u).T
            for a in range(3):
                for ii, i in enumerate(sites):
                    out[a, ii] += np.trace(sig[a]/2.@rho[2*i:2*i+2,
                            2*i:2*i+2]).real
        return out/len(Hs)
    dB = 1e-5
    X = np.zeros((3, 3, len(sites), len(sites))) # d<S^a_i>/dB^b_j
    for jj, j in enumerate(sites):
        for b in range(3):
            X[:, b, :, jj] = (moments(dB, j, b) - moments(-dB, j, b))/(2*dB)
    ref = {"zz": X[2, 2], "+-": X[0, 0] + X[1, 1] - 1j*X[0, 1] + 1j*X[1, 0]}
    for comp in ("zz", "+-"):
        es, chi, C = h2.get_moment_spinchi(q=[0., 0., 0.], energies=[0.0],
                component=comp, orbitals="both", nk=nk, delta=1e-6,
                curie=True)
        assert abs(ref[comp][0, 1]) > 1e-2 # a cross term to test
        assert np.max(np.abs(chi[0] - C/T - ref[comp])) < 1e-4


def test_bubble_with_widths_is_the_one_of_the_green_function():
    """With a bath under the orbitals the Green function of the mean field
    is (z - h + i W)^-1, with the spinon width Z gamma_f, and the bubble
    is an integral over the spectral function rho(e) and the Green
    function, which the routine does with digamma functions. Here it is
    done by quadrature on a cluster of two sites."""
    h2 = open_chain(2, U=3.0, V=1.0, electrons=3, T=0.05)
    T, delta = h2.temperature, 0.07
    ws = np.array([-0.7, 0.3, 1.1])
    es, chi = h2.get_moment_spinchi(energies=ws, component="+-",
            orbitals="both", delta=delta, gamma_c=0.2, gamma_f=0.6)
    pairs = h2._kondo_pairs
    width = np.zeros(4*len(pairs)) # gamma_c, and Z gamma_f on the spinon
    for m, (c, f) in enumerate(pairs):
        width[[2*c, 2*c+1]] = 0.2
        width[[2*f, 2*f+1]] = 0.6*h2.quasiparticle_weight[m]
    sites = spinonchi._selected_sites(pairs, None, "both")
    H = np.array(h2.get_hk_gen()([0., 0., 0.]))
    n = len(H)
    def op(o, i):
        m = np.zeros((n, n), dtype=np.complex128)
        m[2*i:2*i+2, 2*i:2*i+2] = o
        return m
    A = [op(spinonchi._SP, i) for i in sites] # S^+
    B = [op(spinonchi._SM, i) for i in sites] # S^-
    lam, R = np.linalg.eig(H - 1j*np.diag(width))
    Li = np.linalg.inv(R)
    def G(z): return np.einsum("in,nj,en->eij", R, Li, 1./(z[:, None] - lam))
    def dag(m): return np.conjugate(np.swapaxes(m, 1, 2))
    eps = np.arange(-40., 3., 1e-3) # f(e) cuts above, 1/e^3 tail below
    Ge = G(eps + 0j)
    rho = 1j*(Ge - dag(Ge))/(2*np.pi)
    f = expit(-eps/T)
    for iw, w in enumerate(ws):
        G1, G2 = G(eps - w + 1j*delta), dag(G(eps + w + 1j*delta))
        for i in range(len(sites)):
            X1, X2 = rho@A[i]@G1, G2@A[i]@rho
            for j in range(len(sites)):
                t = np.einsum("eab,ba->e", X1 + X2, B[j])
                ref = np.trapezoid(f*t, eps)
                assert abs(chi[iw, i, j] - ref) < 1e-4
