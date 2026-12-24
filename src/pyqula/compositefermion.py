"""Composite fermions of a fractional Chern insulator by flux attachment

Chern-Simons flux attachment at mean-field level, with a uniform density,
following Lu and Santos, arXiv:2406.03530 (Phys. Rev. Lett. 133, 186602).
The flux goes to all the electrons counted by the filling. Their model of
the two valence bands of twisted MoTe2, with nu holes in the upper band, is
the filling 1-nu/2. On the honeycomb lattice add_haldane(t) gives an
imaginary second-neighbor hopping t*sqrt(3)/2, so their hopping
0.2*exp(2pi i/3) is tij=[1,-0.1,...] with add_haldane(0.2). Each
electron carries nflux flux quanta (nflux even), so at a density of n
electrons per unit cell the composite fermions see the tight-binding band
in a uniform field of nflux*n flux quanta per cell. This is a Hofstadter
problem, solved on a supercell of q cells with q the denominator of n. An
integer number of composite fermion bands is filled, n*q per supercell.

The Hall conductivity follows from the Streda relation. Near a gap of the
composite fermions, n = n0 + C_cf*phi_cf, with phi_cf = phi - nflux*n the
field they see when the electrons see phi. Solving for n gives

    sigma_xy = dn/dphi = C_cf/(1 + nflux*C_cf)

in units of e^2/h, with C_cf the Chern number of the filled composite
fermion bands. For nflux=2, C_cf=1 gives 1/3 and C_cf=-2 gives 2/3.

Sign convention. In pyqula a Peierls field of one flux quantum through the
supercell (add_periodic_peierls(1)) moves C states below the gap of a band
with Chern number C, measured on the Haldane model, so dn/dphi = +C. The
attached flux is then -nflux*n per cell in the field of
add_periodic_peierls, which gives the relation above with the Chern
number of h.get_chern().

The approximation is uncontrolled in the usual sense: the density and the
flux are uniform, the gauge fluctuations are neglected, and the interaction
does not enter, so the result says which plateau is allowed and not how
stable it is. future_development/composite_fermion_fci.md compares it with
the preferred-charge composite fermion Hamiltonian, which carries V(q).
"""
from fractions import Fraction
import numpy as np


def _check_nflux(nflux):
    try: is_integer = float(nflux).is_integer()
    except (TypeError,ValueError):
        raise TypeError("the number of attached flux quanta nflux must be an "
          +"even integer, and it is "+repr(nflux))
    if not is_integer or int(nflux)%2!=0 or int(nflux)==0:
        raise ValueError("composite fermions of electrons attach an even, "
          +"nonzero number of flux quanta, and nflux="+str(nflux))
    return int(nflux)


def electron_density(h,filling,max_denominator=1000):
    """Electrons per unit cell as an exact fraction

    filling is the fraction of the states of h that are occupied (as in
    h.get_filling), a float or a fractions.Fraction. The density is
    filling times the number of orbitals of the cell."""
    norb = h.intra.shape[0] # states per unit cell
    if isinstance(filling,Fraction): f = filling # exact as given
    else:
        try: f = Fraction(filling)
        except (TypeError,ValueError):
            raise TypeError("filling must be a number, and it is "
                    +repr(filling))
        f = f.limit_denominator(max_denominator)
        if abs(float(f)-float(filling))>1e-8:
            raise ValueError("the filling "+str(filling)+" is not a fraction "
              +"with a denominator up to "+str(max_denominator)+"; pass it "
              +"as fractions.Fraction(p,q)")
    if not 0<f<1:
        raise ValueError("the filling must be between 0 and 1, the fraction "
          +"of the states that are occupied, and it is "+str(filling))
    return f*norb


def composite_fermion_hamiltonian(h,filling,nflux=2,nk=20):
    """Hamiltonian of the composite fermions of h at a given filling

    Returns a supercell of q cells (along a2), q the denominator of the
    density, with nflux*n flux quanta per cell attached and the Fermi level
    in the middle of the gap above the n*q filled bands, so that the
    states with E<0 are the filled composite fermion bands. nk is the
    k-mesh, nk x nk, on which the gap is located."""
    nflux = _check_nflux(nflux)
    if h.dimensionality!=2:
        raise ValueError("flux attachment needs a two-dimensional periodic "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality))
    if h.has_eh:
        raise NotImplementedError("flux attachment is not implemented for a "
          +"Hamiltonian with the electron-hole (Nambu) degree of freedom")
    n = electron_density(h,filling) # electrons per cell
    q = n.denominator # cells of the supercell
    phi = -nflux*n*q # flux quanta through the supercell, an integer
    hcf = h.get_supercell((1,q)) # magnetic supercell
    hcf.add_periodic_peierls(int(phi)) # attached flux
    nocc = int(n*q) # filled composite fermion bands
    gap,mid = _gap_above(hcf,nocc,nk=nk)
    hcf.add_onsite(-mid) # Fermi level in the middle of the gap
    return hcf


def _gap_above(h,nocc,nk=20):
    """Indirect gap between the band nocc-1 and the band nocc, and its
    middle, on an nk x nk mesh"""
    from .check import require_hermitian
    require_hermitian(h,"the gap of the composite fermions")
    hk = h.get_hk_gen()
    top,bottom = -np.inf,np.inf
    ks = np.linspace(0.,1.,nk,endpoint=False)
    for k1 in ks:
        for k2 in ks:
            m = hk(np.array([k1,k2,0.]))
            if hasattr(m,"toarray"): m = m.toarray()
            e = np.linalg.eigvalsh(np.asarray(m))
            top = max(top,e[nocc-1])
            bottom = min(bottom,e[nocc])
    return bottom-top,(bottom+top)/2.


def composite_fermion_gap(h,filling,nflux=2,nk=20):
    """Indirect gap of the composite fermions above the filled bands, in
    the energy units of h; negative when the bands overlap"""
    hcf = composite_fermion_hamiltonian(h,filling,nflux=nflux,nk=nk)
    n = electron_density(h,filling)
    return _gap_above(hcf,int(n*n.denominator),nk=nk)[0]


def composite_fermion_hall(h,filling,nflux=2,nk=20,gaptol=1e-6):
    """Hall conductivity of the composite fermion state, in units of e^2/h

    sigma_xy = C_cf/(1 + nflux*C_cf), C_cf the Chern number of the filled
    composite fermion bands. Returns nan when the composite fermion gap is
    smaller than gaptol, since the state is then compressible."""
    nflux = _check_nflux(nflux)
    hcf = composite_fermion_hamiltonian(h,filling,nflux=nflux,nk=nk)
    n = electron_density(h,filling)
    nocc = int(n*n.denominator)
    if _gap_above(hcf,nocc,nk=nk)[0]<gaptol: return np.nan
    c = int(np.round(hcf.get_chern(nk=nk)))
    return c/(1.+nflux*c)
