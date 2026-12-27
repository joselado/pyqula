"""The Chebyshev (KPM) Kubo conductivity of conductivitytk/kpmkubo.py
against the band calculation of conductivity.py.

The KPM path builds the same velocity operator sparsely and expands the
spectral density of two currents in Chebyshev polynomials, so on a small
cell it must reproduce the Lehmann sum: exactly for the moments, to the
kernel line shape for the spectrum, and to the stochastic error bar for
random vectors. The Hall part is pinned against the Chern number.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula import topology
from pyqula.conductivitytk import kpmkubo


def _disordered_cell(seed=1):
    """Gapped honeycomb (sublattice imbalance 0.5, gap 1) in a 3x3
    supercell, 18 orbitals, with random onsite disorder of width 0.3, below
    the gap"""
    rng = np.random.default_rng(seed)
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    h.intra = h.intra + np.diag(0.3*(rng.random(len(g.r))-0.5))
    return h


def _haldane(t2):
    """Spinless Haldane model with the Fermi level in the gap, as in
    test_optical_conductivity.py"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.shift_fermi(0.3)
    return h


@pytest.mark.parametrize("shift",[1.2])
def test_kpm_full_conductivity_matches_the_band_calculation(shift):
    """The reactive part is the Kramers-Kronig transform of the absorptive
    one, so the full complex sigma_xx(w), real and imaginary parts, follows
    the band calculation to the same few percent as the absorption (3% of
    the peak, against 2.6% for the absorptive part alone, in the gap), and
    its Hermitian part is the absorptive part exactly. With the Fermi level
    in a band the Drude peak dominates, and its reactive tail is held to 4%.
    KPM takes the Drude peak as a sum over the Fermi surface on the mesh, and
    so does the band calculation with a window, here one with every band"""
    h = _disordered_cell()
    h.shift_fermi(shift)
    ws = np.linspace(0.,4.,21)
    kw = dict(energies=ws,nk=2,T=0.05,delta=0.05)
    ws,s0 = h.get_optical_conductivity(ewindow=[-20.,20.],**kw)
    ws,s1 = h.get_optical_conductivity(integration="kpm",kernel="lorentz",
            trace="exact",**kw)
    ws,sa = h.get_optical_conductivity(integration="kpm",kernel="lorentz",
            trace="exact",reactive=False,**kw)
    for a in range(2):
        ref = s0[:,a,a]
        scale = np.max(np.abs(ref))
        assert np.max(np.abs(ref.imag)) > 0.3*scale # a real signal
        assert np.max(np.abs(s1[:,a,a]-ref)) < 0.05*scale
    herm = (s1+np.conj(np.transpose(s1,(0,2,1))))/2.
    assert np.max(np.abs(herm-sa)) < 1e-10*np.max(np.abs(sa))


def test_the_drude_weight_is_positive_on_a_coarse_mesh():
    """The DC conductivity of a metal is positive. On a mesh of 2x2 the bands
    of this cell hide the Fermi surface, and the weight that the f-sum rule
    leaves for the Drude peak is negative. The result keeps its positive
    part"""
    h = _disordered_cell()
    h.shift_fermi(1.2)
    with pytest.warns(UserWarning,match="too coarse"):
        D = h.get_drude_weight(nk=2,T=0.05)
        s = h.get_optical_conductivity(energies=[0.],nk=2,T=0.05,
                delta=0.05)[1][0]
    assert np.min(np.linalg.eigvalsh(D)) > -1e-12
    assert np.min(np.linalg.eigvalsh((s+np.conj(s).T)/2.)) > -1e-12


@pytest.mark.parametrize("t2",[0.2])
def test_kpm_hall_conductivity_at_zero_frequency_is_the_chern_number(t2,
        tmp_path,monkeypatch):
    """At w -> 0 the reactive part of sigma_xy is the DC Hall conductivity,
    the Kramers-Kronig integral of the circular dichroism over all
    frequencies, so 2 pi Re sigma_xy(0) = -C in the gap. This route never
    goes through the Kubo-Bastin formula, so it is an independent check of
    both"""
    monkeypatch.chdir(tmp_path) # topology.chern writes *.OUT files to cwd
    h = _haldane(t2)
    c = round(topology.chern(h,nk=20))
    assert c != 0
    ws,s = h.get_optical_conductivity(energies=[0.,0.02],nk=12,T=0.02,
            delta=0.1,integration="kpm",trace="exact")
    assert np.allclose(2.*np.pi*s[:,0,1].real,-c,atol=0.02)
    assert np.allclose(s[:,1,0].real,-s[:,0,1].real,atol=1e-3)


def test_singleshot_matches_the_lorentzian_kubo_greenwood_formula():
    """mode="singleshot" is pi sum_nm |v_nm|^2 L(E-E_n) L(E-E_m)/V with L a
    Lorentzian of half width delta/2: with the exact trace the Chebyshev
    series of Im G gives it to its truncation, at every Fermi level, for
    both directions of a cell without any symmetry between them"""
    rng = np.random.default_rng(1)
    g = geometry.honeycomb_lattice().get_supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.2)
    h.intra = h.intra + np.diag(0.6*(rng.random(len(g.r))-0.5))
    fermis = np.array([-2.,-1.2,0.9,1.7])
    delta = 0.1
    s = h.get_dc_conductivity(fermi=fermis,nk=2,delta=delta,
            mode="singleshot",trace="exact")
    st = kpmkubo._Bounds(h,nk=2)
    eta = delta/2.
    L = lambda x: (eta/np.pi)/(x**2+eta**2)
    ref = np.zeros((len(fermis),3))
    for k in st.ks:
        es,U = np.linalg.eigh(st.ops.hamiltonian(k).toarray())
        for al in st.dirs:
            v = U.conj().T@st.ops.velocity(k,al).toarray()@U
            for j,E in enumerate(fermis):
                ref[j,al] += np.pi*np.sum(np.abs(v)**2*
                        np.outer(L(E-es),L(E-es)))
    ref /= st.V
    for al in st.dirs:
        assert np.max(np.abs(s[:,al,al]-ref[:,al])) < 1e-7*np.max(ref)
    assert np.all(np.isnan(s[:,0,1])) # not computed
    assert np.all(s[:,2,2]==0.) # no current along z
    # the random vectors are unbiased
    se,ee = h.get_dc_conductivity(fermi=fermis,nk=2,delta=delta,
            mode="singleshot",ntries=16,seed=3,return_error=True)
    assert np.all(np.abs(se[:,0,0]-s[:,0,0]) < 4.*ee[:,0,0])


def test_singleshot_at_finite_temperature():
    """At T>0 the single-shot conductivity is int dE (-df/dE) of the one at
    T=0: pi sum_nm |v_nm|^2 int dE (-df/dE) L(E-E_n) L(E-E_m)/V from the
    eigenstates, integrated here on a fine grid. T is below and above the
    broadening, and the levels are at the edge and inside the band. A
    temperature below the rounding of the Fermi level gives the one at T=0"""
    h = _disordered_cell()
    st = kpmkubo._Bounds(h,nk=2)
    fermis = np.array([-2.8,0.4])
    delta = 0.2
    grid = np.linspace(-12.,12.,12001)
    L = lambda x: (delta/2./np.pi)/(x**2+delta**2/4.)
    for T in (0.03,0.3):
        s = h.get_dc_conductivity(fermi=fermis,nk=2,delta=delta,T=T,
                mode="singleshot",trace="exact",component="xx")
        s0 = np.zeros(len(grid)) # at zero temperature
        for k in st.ks:
            es,U = np.linalg.eigh(st.ops.hamiltonian(k).toarray())
            v = U.conj().T@st.ops.velocity(k,0).toarray()@U
            l = L(grid[None,:]-es[:,None])
            s0 += np.pi*np.sum(l*(np.abs(v)**2@l),axis=0)/st.V
        x = np.clip((grid[None,:]-fermis[:,None])/(2.*T),-300.,300.)
        ref = np.trapezoid(s0/(4.*T*np.cosh(x)**2),grid,axis=1)
        assert np.allclose(s,ref,atol=1e-6*np.max(ref),rtol=0.)
    cold = [h.get_dc_conductivity(fermi=fermis,nk=2,delta=delta,T=T,
            mode="singleshot",trace="exact",component="xx")
            for T in (0.,1e-17)]
    assert np.allclose(cold[1],cold[0],rtol=1e-8,atol=0.)


def test_random_vectors_agree_with_the_exact_trace():
    """The stochastic trace is unbiased: with fixed seeds the estimate lies
    within a few standard errors of the exact trace, and the error bar
    shrinks with the number of random vectors"""
    h = _disordered_cell()
    ws = np.linspace(0.5,2.5,9)
    # the reactive part is linear in the moments, so it is unbiased when
    # the absorptive one is, and it is left out to keep the test fast
    kw = dict(energies=ws,nk=1,T=0.05,delta=0.2,npol=40,reactive=False)
    ws,ex = kpmkubo.optical_conductivity(h,trace="exact",**kw)
    errs = []
    for ntries in [4,16]:
        ws,s,e = kpmkubo.optical_conductivity(h,ntries=ntries,seed=7,
                return_error=True,**kw)
        d = np.abs(s[:,0,0]-ex[:,0,0])
        assert np.all(d < 4.*e[:,0,0] + 1e-3*np.max(ex[:,0,0].real))
        errs.append(np.mean(e[:,0,0]))
    assert errs[1] < errs[0]


@pytest.mark.parametrize("t2",[0.2])
def test_kubo_bastin_hall_conductivity_is_the_chern_number(t2,tmp_path,
        monkeypatch):
    """The Kubo-Bastin DC tensor holds the Fermi sea, so in the gap of a
    Chern insulator sigma_xy 2 pi = -C, the sign of conductivity.py, while
    sigma_xx vanishes. A scan over Fermi levels inside the gap gives the
    same plateau"""
    monkeypatch.chdir(tmp_path) # topology.chern writes *.OUT files to cwd
    h = _haldane(t2)
    c = round(topology.chern(h,nk=20))
    assert c != 0
    s = h.get_dc_conductivity(fermi=[-0.2,0.,0.2],nk=12,T=0.01,npol=200,
            trace="exact")
    assert np.allclose(2.*np.pi*s[:,0,1],-c,atol=5e-3)
    assert np.allclose(s[:,1,0],-s[:,0,1],atol=1e-6)
    assert np.max(np.abs(s[:,0,0])) < 1e-4


def test_f_sum_rule_of_a_finite_flake():
    """For a finite system the velocity is v = i[H,X] and the f-sum rule
    int Re sigma_xx dw = pi Tr[f(H) (-[[H,X],X])] holds exactly, at any
    size, so the integral of the KPM absorption over all frequencies must
    give pi times the weight. (On a k-mesh the same identity needs the
    k-integral converged, which a supercell at the Gamma point reaches
    only when it is large.)"""
    rng = np.random.default_rng(2)
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.dimensionality = 0 # an 18-site flake with open edges
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    h.intra = h.intra + np.diag(0.3*(rng.random(len(g.r))-0.5))
    W = kpmkubo.sum_rule_weight(h,T=0.05,trace="exact")[0,0]
    # the same weight from the eigenstates
    H = np.array(h.intra)
    x = np.array(g.r)[:,0]
    tau = -H*(x[None,:]-x[:,None])**2
    es,U = np.linalg.eigh(H)
    f = 1./(1.+np.exp(es/0.05))
    Wex = np.sum(f*np.real(np.diag(U.conj().T@tau@U)))
    assert abs(W-Wex) < 1e-4*abs(Wex)
    ws = np.linspace(0.,7.,281)
    ws,s = kpmkubo.optical_conductivity(h,energies=ws,T=0.05,delta=0.1,
            trace="exact",component="xx")
    weight = 2.*np.trapezoid(s.real,ws) # Re sigma_xx is even in w
    assert abs(weight-np.pi*Wex) < 0.01*np.pi*Wex


def _box_reference(st, mu, w, fermi, n=200):
    """pi/|w| times the integral of rho_ab(E,E+w) over the box between
    fermi-w and fermi, with rho_ab(E,E') = sum_nm mu_nm phi_n(E') phi_m(E)
    the double series of the module docstring, by Gauss-Legendre on the box
    itself, so no node of absorptive() is used"""
    a, b, M = st.a, st.b, st.M
    lo, hi = fermi-max(w, 0.), fermi-min(w, 0.)
    xg, wg = np.polynomial.legendre.leggauss(n)
    E = (hi-lo)*xg/2. + (hi+lo)/2.

    def phi(E): # phi_n(E), (M,len(E))
        x = (E-b)/a
        return kpmkubo._phi(x, M)/(np.pi*a*np.sqrt(1.-x**2))
    rho = np.einsum("abnm,nj,mj->abj", mu, phi(E+w), phi(E))
    return np.pi*(rho@(wg*(hi-lo)/2.))/abs(w)


@pytest.mark.parametrize("on_node", [False])
def test_zero_temperature_absorption_is_the_box_integral(on_node):
    """At T=0 the absorptive part is pi/|w| times the integral of the
    double Chebyshev series rho(E,E+w) over the box between fermi-w and
    fermi. On a metallic cell with exact moments it agrees with that
    integral done by Gauss-Legendre on the box, for boxes 20 and 3 times
    narrower than the node spacing, a few spacings wide, much wider, and
    of the other sign, with the Fermi level between two nodes.

    The box used to be sampled on the nodes, so a box narrower than their
    spacing held zero or one of them and gave 0 or several times the
    integral"""
    h = _disordered_cell()
    h.shift_fermi(1.2) # the Fermi level in the valence band, a metal
    st = kpmkubo._Setup(h, nk=2, npol=60)
    mu = kpmkubo.exact_moments(st)
    ne = 4*st.M
    E = st.a*np.cos(np.pi*(np.arange(ne)+0.5)/ne) + st.b
    j = np.argmin(np.abs(E-0.05))
    spacing = abs(E[j+1]-E[j])
    fermi = E[j] + 0.37*(E[j+1]-E[j]) # between two nodes
    ws = np.array([spacing/20., spacing/3., 2.5*spacing, 0.4, -spacing/7.])
    out = kpmkubo.absorptive(st, mu, ws, fermi=fermi, T=0.)
    ref = [_box_reference(st, mu, w, fermi) for w in ws]
    scale = max(np.max(np.abs(r)) for r in ref)
    assert scale > 1e-3 # a real signal
    d = st.dirs
    for iw in range(len(ws)):
        assert np.max(np.abs(out[iw][np.ix_(d, d)]-ref[iw])) < 1e-6*scale, \
                ws[iw]


def test_drude_peak_of_a_clean_metal_at_every_fermi_level():
    """The longitudinal DC conductivity of a clean chain is the top of the
    Drude peak, D(E_F,T)/delta, from the band center to close to the band
    edge, with D the Drude weight of the bands"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    fermis,delta,T = [0.,-1.,-1.5,-1.8],0.1,0.05
    s = h.get_dc_conductivity(fermi=fermis,nk=200,delta=delta,T=T,
            trace="exact",component="xx")
    ref = []
    for mu in fermis:
        hm = h.copy()
        hm.shift_fermi(-mu) # the Fermi level at mu
        ref.append(conductivity.drude_weight(hm,nk=200,T=T)[0,0]/delta)
    assert np.allclose(s,ref,rtol=2e-2)
