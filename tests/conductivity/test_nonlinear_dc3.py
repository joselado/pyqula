"""Physical invariants of the third-order dc conductivity in powers of tau
(src/pyqula/conductivitytk/nonlineardc.py, order=3): the nonlinear Drude
term (tau^3) and the Berry connection polarizability term (tau^1) of Liu et
al., arXiv:2106.04931.

The Drude term is pinned against nonlinear_drude_conductivity on a
spin-conserving magnet and on a honeycomb cell of area 3 sqrt(3)/2, and
against a Fermi-surface form built from the vertices of shg.py on a Rashba
metal. The BCP term, computed in a
Fermi-surface form after two integrations by parts and a symmetrization, is
pinned against the semiclassical current of Liu et al., Eq. (j3), evaluated
directly with spectral k-derivatives of the band-resolved polarizability, and
against their Fermi-sea form, Eq. (chiI). The rest are symmetries: rotation
covariance, C3 isotropy and the mirror zero of the transverse response, a
one-band zero, time-reversal and inversion evenness, the block trace in
degenerate multiplets, the spin doubling and the 3D cell volume.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import strain
from pyqula.multihopping import MultiHopping
from pyqula.conductivitytk import kubo
from pyqula.conductivitytk import shg
from pyqula.conductivitytk import nonlineardc
from pyqula.conductivitytk import nonlineardrude
from pyqula.specialhamiltoniantk import xwave
from pyqula.dostk.simplexdos import uniform_mesh


sx = np.array([[0.,1.],[1.,0.]],dtype=np.complex128)
sy = np.array([[0.,-1j],[1j,0.]],dtype=np.complex128)
sz = np.array([[1.,0.],[0.,-1.]],dtype=np.complex128)

LAB4 = [a+b+c+d for a in "xy" for b in "xy" for c in "xy" for d in "xy"]


def _ezawa_altermagnet(phi=0.,J=0.05,lam=0.3,mu=-2.5):
    """Ezawa's d-wave altermagnet with Rashba coupling, arXiv:2409.09241"""
    n = [np.sin(phi),np.cos(phi),0.]
    ns = n[0]*sx + n[1]*sy + n[2]*sz
    g = geometry.square_lattice()
    h = g.get_hamiltonian(has_spin=True)
    dd = h.get_multihopping().get_dict()
    for (R,s) in [((1,0,0),-1.),((-1,0,0),-1.),((0,1,0),1.),((0,-1,0),1.)]:
        dd[R] = np.asarray(dd[R]) + s*J*ns
    h.set_multihopping(MultiHopping(dd))
    h.add_rashba(lam)
    h.shift_fermi(-mu)
    return h


def _rashba_square_metal(mu=-2.5):
    """Ezawa's altermagnet at a strong exchange along a generic in-plane
    direction plus a Zeeman field along z: two bands that never touch, spin
    not conserved, so nonlinear_drude_conductivity refuses it"""
    h = _ezawa_altermagnet(phi=0.4,J=0.3,mu=mu)
    h.add_zeeman([0.,0.,0.2])
    return h


def _dwave_altermagnet(mu=-2.):
    """The d-wave altermagnet of nonlineardrude's tests: spin conserved,
    the two spin bands cross on the diagonals"""
    h = xwave.xwave_magnet(wave="d",J=0.3,t=-1.)
    h.shift_fermi(-mu)
    return h


def _strain(h,s=0.15):
    """Uniaxial strain along a generic in-plane direction, which breaks C3
    and the mirrors and keeps inversion and time reversal"""
    strain.uniaxial_strain(h,d=np.array([1.,0.4,0.]),s=s)
    return h


def _gapped_honeycomb(mass=0.5,haldane=0.,s=0.,mu=0.9):
    """Spinless honeycomb lattice with a staggered mass (gap 1.0, C3v and
    time reversal), optionally with a Haldane term and uniaxial strain"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(mass)
    if haldane!=0.: h.add_haldane(haldane)
    if s!=0.: _strain(h,s)
    h.shift_fermi(-mu)
    return h


def _tensor(h,term,**kw):
    """The in-plane (2,2,2,2) tensor of one third-order term"""
    s = nonlineardc.nonlinear_dc_conductivity(h,order=3,term=term,
            components=LAB4,**kw)
    t = np.zeros((2,2,2,2))
    for c in LAB4: t[tuple("xy".index(x) for x in c)] = s[c]
    return t


def _mesh_bands(h,ks,degeneracy_tol=1e-6):
    """Band energies and the band-diagonal u_a, u_ab and Gt_ab of
    nonlineardc._band_blocks on the k-points ks"""
    tms,dirs,d,hkgen,cellvol,scale = shg._derivative_tensors(h)
    es,h1,h2,h3 = shg._eigenbasis_derivatives(tms,dirs,d,hkgen,ks)
    b = nonlineardc._band_blocks(es,h1,h2,degeneracy_tol*scale)
    def diag(X): return np.real(np.einsum("...nn->...n",X))
    return es,diag(b["u"]),diag(b["ubc"]),diag(b["Gt"]),cellvol


def _spectral_derivative(h,X,nk):
    """Cartesian derivatives [d_x X, d_y X] of an array X[k,...] on the
    uniform nk x nk mesh, from the spectral derivative in reduced
    coordinates and the Jacobian of kubo._cell_factors"""
    jac = kubo._cell_factors(h)[1]
    freq = 2.*np.pi*1j*np.fft.fftfreq(nk,d=1./nk)
    freq[nk//2] = 0. # the Nyquist component has no derivative
    shape = X.shape[1:]
    x = np.fft.fft2(X.reshape((nk,nk)+shape),axes=(0,1))
    f1 = freq.reshape((nk,1)+(1,)*len(shape))
    f2 = freq.reshape((1,nk)+(1,)*len(shape))
    dk = [np.real(np.fft.ifft2(x*f1,axes=(0,1))).reshape(X.shape),
          np.real(np.fft.ifft2(x*f2,axes=(0,1))).reshape(X.shape)]
    return [jac[0,a]*dk[0] + jac[1,a]*dk[1] for a in range(2)]


def test_third_order_drude_matches_nonlinear_drude():
    """tau^3 <f d_a d_b d_c d_d eps> on the whole Hamiltonian against
    nonlinear_drude_conductivity at l = 3, which runs the two spin blocks
    separately, on the d-wave altermagnet whose spin bands cross on the
    diagonals (the Kato block form on the whole Hamiltonian against two
    nondegenerate problems), and on the strained spinful honeycomb metal,
    whose cell is not of unit area. On a Rashba metal, where spin is not
    conserved and nonlinear_drude_conductivity refuses, against the
    Fermi-surface form <f'' u_a u_d u_bc> - <w u_ad u_bc> (two integrations
    by parts) built from the vertices of shg.py, which shares nothing with
    the Rayleigh-Schroedinger recursion"""
    T,tau = 0.2,1.3
    comps = ["xxxx","xxyy","yxxy","yyyy","xyyy","yxxx"]
    h = _dwave_altermagnet()
    s1 = nonlineardc.nonlinear_dc_conductivity(h,order=3,term="drude",
            tau=tau,nk=60,T=T,components=comps)
    s2 = nonlineardc.nonlinear_dc_conductivity(h,order=3,term="drude",
            tau=tau,nk=120,T=T,components=comps)
    scale = max(abs(s2[c]) for c in comps)
    assert scale>1e-3
    for c in comps:
        assert abs(s1[c]-s2[c])<1e-6*scale # converged in nk
        ref = nonlineardrude.nonlinear_drude_conductivity(h,field=c[1:],
                current=c[0],channel="charge",nk=120,T=T,tau=tau)
        assert abs(s2[c]-ref)<1e-8*scale
    assert abs(s2["xxxx"])>1e-1*scale # a longitudinal response
    # the same identity on the honeycomb lattice, whose cell has the area
    # 3 sqrt(3)/2: every other magnitude check of the tau^3 term is on a
    # cell of unit area, where a missing 1/V_cell goes unnoticed
    h = _gapped_honeycomb(s=0.15)
    h.turn_spinful()
    cs = ["xxxx","yxxy","xyyy"]
    s = nonlineardc.nonlinear_dc_conductivity(h,order=3,term="drude",
            tau=tau,nk=30,T=T,components=cs)
    scale = max(abs(s[c]) for c in cs)
    assert scale>1e-2
    for c in cs:
        ref = nonlineardrude.nonlinear_drude_conductivity(h,field=c[1:],
                current=c[0],channel="charge",nk=30,T=T,tau=tau)
        assert abs(s[c]-ref)<1e-8*scale
    h = _rashba_square_metal()
    nk = 240
    s = nonlineardc.nonlinear_dc_conductivity(h,order=3,term="drude",tau=tau,
            nk=nk,T=T,components=comps)
    s2 = nonlineardc.nonlinear_dc_conductivity(h,order=3,term="drude",
            tau=tau,nk=nk//2,T=T,components=comps)
    with pytest.raises(ValueError,match="spin is not a good quantum number"):
        nonlineardrude.nonlinear_drude_conductivity(h,field="xxx",nk=8)
    ks = uniform_mesh(2,nk)
    es,u,ubc,Gt,cellvol = _mesh_bands(h,ks)
    assert np.min(np.diff(es,axis=1))>1e-2 # no band touching
    w,f2 = nonlineardc._weights(es,T)
    scale = max(abs(s[c]) for c in comps)
    assert scale>1e-3
    for c in comps:
        a,b,cc,d = [kubo._index(x) for x in c]
        assert abs(s[c]-s2[c])<1e-6*scale
        ref = np.sum(f2*u[:,a]*u[:,d]*ubc[:,b,cc] - w*ubc[:,a,d]*ubc[:,b,cc])
        ref *= tau**3/(len(ks)*cellvol)
        assert abs(s[c]-ref)<1e-6*scale


def test_bcp_term_is_the_semiclassical_current():
    """The BCP term contracted with a field, sum sigma_abcd E_b E_c E_d,
    against the tau-linear current of Liu et al. Eq. (j3) evaluated
    directly, with no integration by parts and no symmetrization:

      j = -tau int [ v (E.d)(eps2 f0') + d eps2 (E.d) f0
                     + E x Omega1 (E.d) f0 ],

    eps2 = -(1/2) E.Gt.E, A1 = Gt.E and Omega1_ab = d_a A1_b - d_b A1_a,
    with the k-derivatives of the band-resolved Gt spectral on the mesh and
    those of f0 analytic, and against their Fermi-sea form, Eq. (chiI),
    with the second derivative of Gt spectral. On a strained gapped
    honeycomb metal, nondegenerate everywhere, with no rotation or mirror
    left to constrain the tensor; three field directions"""
    h = _gapped_honeycomb(s=0.15)
    T,tau,nk = 0.2,0.7,120
    sig = _tensor(h,"bcp",tau=tau,nk=nk,T=T)
    sig2 = _tensor(h,"bcp",tau=tau,nk=nk//2,T=T)
    big = np.max(np.abs(sig))
    assert big>1e-4
    assert np.allclose(sig,sig2,atol=1e-6*big) # converged in nk
    ks = uniform_mesh(2,nk)
    es,u,ubc,Gt,cellvol = _mesh_bands(h,ks)
    assert np.min(np.diff(es,axis=1))>0.5
    f = kubo._fermi(es,T)
    w,f2 = nonlineardc._weights(es,T)
    Gt = Gt[:,0:2,0:2]
    u = u[:,0:2]
    dG = _spectral_derivative(h,Gt,nk) # dG[c][k,a,b,n] = d_c Gt_ab
    ddG = [_spectral_derivative(h,dG[c],nk) for c in range(2)]
    norm = 1./(len(ks)*cellvol)
    for theta in [0.3,1.1,2.4]:
        E = np.array([np.cos(theta),np.sin(theta)])
        eps2 = -0.5*np.einsum("a,kabn,b->kn",E,Gt,E)
        deps2 = [-0.5*np.einsum("a,kabn,b->kn",E,dG[c],E) for c in range(2)]
        A1 = np.einsum("kabn,b->kan",Gt,E)
        dA1 = [np.einsum("kabn,b->kan",dG[c],E) for c in range(2)]
        Eu = np.einsum("a,kan->kn",E,u) # (E.d) f0 = -w E.u
        Edeps2 = E[0]*deps2[0] + E[1]*deps2[1]
        j = np.zeros(2)
        for a in range(2):
            ja = u[:,a]*(f2*Eu*eps2 - w*Edeps2) # v_a (E.d)(eps2 f0')
            ja += deps2[a]*(-w*Eu) # d_a eps2 (E.d) f0
            for b in range(2): # (E x Omega1)_a = E_b Omega1_ab
                Om = dA1[a][:,b] - dA1[b][:,a]
                ja += E[b]*Om*(-w*Eu)
            j[a] = -tau*np.sum(ja)*norm
        jt = np.einsum("abcd,b,c,d->a",sig,E,E,E)
        assert np.allclose(jt,j,atol=1e-6*big)
        assert np.max(np.abs(j))>1e-2*big
        # Eq. (chiI): tau int [(-d_a d_b G_cd + d_a d_d G_bc - d_b d_d G_ac)
        # f0 + (1/2) v_a v_b G_cd f0'']
        jc = np.zeros(2)
        EGE = np.einsum("c,kcdn,d->kn",E,Gt,E)
        for a in range(2):
            x = 0.
            for b in range(2):
                for d in range(2):
                    for c in range(2):
                        x = x + E[b]*E[c]*E[d]*(-ddG[b][a][:,c,d]
                                + ddG[d][a][:,b,c] - ddG[d][b][:,a,c])*f
            x = x + 0.5*u[:,a]*Eu*EGE*f2
            jc[a] = tau*np.sum(x)*norm
        assert np.allclose(jt,jc,atol=1e-6*big)
