from . import filewrite
from . import specialhopping
from . import specialgeometry
import numpy as np
from . import geometry


# the keywords of the twisted Hamiltonians that are not of the geometry
_twisted_options = ["dl","has_spin","is_sparse","lamb","lambi","ti"]


def twisted_multilayer_graphene(n=7,ti=0.12,lambi=8.0,lamb=12.0,is_sparse=True,
        g=None,g0=None,has_spin=False,dl=3.0,**kwargs):
    """
    Return the Hamiltonian of twisted bilayer graphene. dl is the distance
    between the layers, where the vertical hopping is ti, g0 the geometry of
    one layer, and the other keywords go to specialgeometry.twisted_bilayer.
    g is a finished twisted geometry, taken as it is instead of the one of
    n, g0 and those keywords, and dl has to be the distance between its layers
    """
    if g is None: g = specialgeometry.twisted_bilayer(n,dz=dl,g=g0,**kwargs)
    elif g0 is not None or len(kwargs)>0:
        names = sorted(kwargs) + ([] if g0 is None else ["g0"])
        raise TypeError("a Hamiltonian of a given geometry g does not take "
                +str(names)+"; the accepted keywords are "
                +str(_twisted_options))
    mgenerator = specialhopping.twisted_matrix(ti=ti,
            lambi=lambi,lamb=lamb,dl=dl)
    h = g.get_hamiltonian(is_sparse=is_sparse,has_spin=has_spin,
            is_multicell=True,mgenerator=mgenerator,
            rcut=specialhopping.interlayer_range(dl))
    return h

# some aliases
twisted_bilayer = twisted_multilayer_graphene
tbg = twisted_bilayer
twisted_bilayer_graphene = tbg

def tdbg(n=4,dl=3.0,shift=None,r=1,**kwargs):
    """Twisted double bilayer Hamiltonian, with a distance dl between
    neighboring layers. shift, one pair per bilayer, and r are the ones of
    specialgeometry.twisted_multilayer, and the other keywords are ti,
    lambi, lamb, is_sparse and has_spin of twisted_multilayer_graphene"""
    unknown = [k for k in kwargs if k not in _twisted_options]
    if len(unknown)>0:
        raise TypeError("tdbg() got unexpected keyword argument(s) "
                +str(sorted(unknown))+"; the accepted ones are "
                +str(sorted(["n","r","shift"]+_twisted_options)))
    g = specialgeometry.tdbg(n,dl=dl,shift=shift,r=r) # TBDG geometry
    return twisted_multilayer_graphene(g=g,dl=dl,**kwargs) # return Hamiltonian


def multilayer_graphene(l=[0],real=False,**kwargs):
  """Return the Hamiltonian of multilayer graphene with the stacking l. With
  real=False the hoppings are 1 between first neighbors and ti between atoms
  on top of each other, in layers at a distance dz. With real=True they
  decay with the distance, as in specialhopping.twisted_matrix, and dl is
  the distance between the layers, where the vertical hopping is ti"""
  d = kwargs.get("dl" if real else "dz",3.0) # distance between the layers
  g = specialgeometry.multilayer_graphene(l=l,dz=d)
  g.center()
  rcut = specialhopping.interlayer_range(d) # the range of the hoppings
  if real: # real tight binding hopping
      mgenerator = specialhopping.twisted_matrix(**kwargs)
      h = g.get_hamiltonian(has_spin=False,
          mgenerator=mgenerator,rcut=kwargs.get("cutoff",rcut))
  else:
      h = g.get_hamiltonian(has_spin=False,
          tij=specialhopping.multilayer(**kwargs),rcut=rcut)
  return h


def flux2d(g,n=1,m=1):
    """Return a Hamiltonian with m flux quanta through a supercell of n
    rectangular cells of the 2d lattice g, stacked along a2

    The field is uniform and the Bloch Hamiltonian periodic for any integer
    m (h.add_periodic_peierls). It used to pass B = 2 pi m/(a2)_y to
    add_peierls, a field whose gauge is not periodic on the cell, so H(k)
    was not Hermitian"""
    from . import sculpt
    from . import supercell
    g = supercell.target_angle(g,0.5) # target a orthogonal cell
    g = sculpt.rotate_a2b(g,g.a1,np.array([1.,0.,0.])) # set in the x direction
    g = g.supercell([1,n,1])
    h = g.get_hamiltonian(has_spin=False)
    h.add_periodic_peierls(m)
    return h



def valence_TMDC(g=None,soc=0.0,**kwargs):
    """Return the Hamiltonian for the valence band of a TMDC, with a hopping
    of phase +-soc*pi, opposite for the two spins. The sign is fixed in space
    (specialhopping.phase_C3), so it is the same for every cell g"""
    if g is None:
        g = geometry.triangular_lattice()
    ft = specialhopping.phase_C3(g,phi=soc,**kwargs)
    h = g.get_hamiltonian(tij=ft,is_multicell=True,has_spin=False)
    h.turn_spinful(enforce_tr=True)
    return h # return the Hamiltonian


def SOC_TMDC(g=None,soc=1.0,**kwargs):
    """Return the Ising SOC for a triangular lattice, with strength soc.
    Its sign is fixed in space (specialhopping.phase_C3), so it is the same
    for every cell g of the lattice.

    Unlike valence_TMDC above, soc is an amplitude here and not a phase:
    the Ising pattern is the phi=1/2 one, and what the parameter sets is
    how strong it is. That is also how the internal caller TMDC_MX2 has
    always used it, multiplying the result by soc externally. It used to
    be accepted and never read, so SOC_TMDC(soc=0.0) -- which reads as
    'no SOC' -- returned the full-strength Hamiltonian."""
    if g is None:
        g = geometry.triangular_lattice()
    ft0 = specialhopping.phase_C3(g,phi=.5,**kwargs)
    ft = lambda r1,r2: 1j*(ft0(r1,r2).imag) # only imaginary part
    h = g.get_hamiltonian(tij=ft,is_multicell=True,has_spin=False)
    h.turn_spinful(enforce_tr=True)
    return soc*h # return the Hamiltonian, with the requested strength


from .specialhamiltoniantk.tmdc import doped_MoS2
from .specialhamiltoniantk.heavyfermion import H2HFH
from .specialhamiltoniantk.fillingmesh import filling_mesh


def three_band_tmdc(material="MoS2",model="TNN",functional="GGA",soc=True,
        fermi="midgap"):
    """Three-band tight-binding model of a group-VIB transition metal
    dichalcogenide monolayer MX2, from G.-B. Liu et al., PRB 88, 085433
    (2013), arXiv:1305.6089: the d_z2, d_xy and d_x2-y2 orbitals of the
    metal atom on a triangular lattice, which describe the bands around
    the K and -K valleys.

    Parameters
    ----------
    material : str
      "MoS2", "WS2", "MoSe2", "WSe2", "MoTe2" or "WTe2"
    model : str
      "TNN" (default), hoppings up to third neighbors, which reproduce the
      three d bands in the whole Brillouin zone, or "NN", first neighbors
      only, accurate around K
    functional : str
      "GGA" (default) or "LDA", the first-principles bands the parameters
      were fitted to; the lattice constant changes with it
    soc : bool or float
      True adds the onsite spin-orbit coupling lambda L.S of the paper,
      with its lambda for the material, and makes the Hamiltonian spinful;
      a number is used as lambda in eV; False gives the spinless model
    fermi : "midgap", float or None
      "midgap" puts the Fermi level in the middle of the gap of the
      undoped monolayer, a number is the energy (in eV, in the paper's
      zero) moved to zero, None keeps the paper's zero

    Energies are in eV and lengths in Angstrom, with the lattice constant
    of the paper. The nearest-neighbor vector is along x, so x is the
    zigzag direction and K = (4 pi/(3a),0). Each orbital is a site of the
    geometry, at the position of the metal atom, in the order d_z2, d_xy,
    d_x2-y2. The model has no chalcogen p orbitals, so the conduction band
    around Gamma and the valence band around M are only qualitative.
    """
    from .specialhamiltoniantk import threebandtmdc
    return threebandtmdc.three_band_tmdc(material=material,model=model,
            functional=functional,soc=soc,fermi=fermi)


def three_band_tmdc_multilayer(layers,t_perp,stacking="H",model="TNN",
        functional="GGA",soc=True,onsite=None,vdw_gap=3.0,fermi="midgap",
        interlayer="dz2"):
    """Multilayer of three-band MX2 monolayers (see three_band_tmdc), for
    instance layers=["MoS2","MoS2","WSe2","WSe2"].

    Parameters
    ----------
    layers : list of str
      the material of each layer, from the bottom
    t_perp : float, triple, or a list of them
      interlayer hopping in eV between the three nearest metal atoms of two
      neighboring layers, one value for every interface or a list with one
      value per interface. The three-band fit has no interlayer hopping, so
      it has to be chosen. With interlayer="dz2" it is a number, the
      hopping between the d_z2 orbitals: in a 2H homobilayer it splits the
      d_z2 valence band at Gamma by exactly 6|t_perp|, and it does not
      couple the K valleys, where the phases of the three bonds add to
      zero. With interlayer="slater_koster" it is (V_sigma,V_pi,V_delta)
    interlayer : str
      "dz2" (default), the d_z2-d_z2 hopping above, or "slater_koster", the
      two-center d-d integrals V_sigma, V_pi, V_delta on the actual bond
      vector, which couple all three orbitals and also the K valleys
    stacking : str or list of str
      "H" (default) puts the next layer rotated by 180 degrees, the 2H
      stacking, where a homobilayer is centrosymmetric and the third layer
      is above the first one; "R" keeps the orientation, the R (3R)
      stacking, where the fourth layer is above the first one. One value
      for every interface, or a list with one value per interface. In
      both, the metal atoms of the next layer are shifted laterally by
      a/sqrt3, to the position of the chalcogens of the layer below, so "H"
      is the 2H stacking of MoS2 (2Hc). With interlayer="dz2" the bands are
      the same for the metal above the hollow site, and with
      "slater_koster" they are not
    model, functional, soc, fermi : as in three_band_tmdc, with each
      layer keeping its own hoppings and spin-orbit coupling
    onsite : list of float
      an energy in eV added to each layer. The energies of the fit are
      not aligned between different materials, so for a heterostructure
      this sets the band alignment; it is also a potential step between
      the layers
    vdw_gap : float
      distance in Angstrom between the chalcogen planes of neighboring
      layers; the metal-metal distance is z_XX + vdw_gap, 6.13 A for MoS2

    All layers share one lattice constant, the average of the layers' a,
    with the hoppings of each layer unchanged, so a heterostructure of
    materials with different a is strained to a common commensurate cell.
    Lengths are in Angstrom and energies in eV, with x along zigzag and
    the stack centered at z = 0. The d_z2-only t_perp does not couple
    the K valleys, so close to the gap the layers stay almost
    independent: in a 2H bilayer a potential step between the layers
    gives only a small in-plane second-harmonic response. The Slater-
    Koster coupling has no such restriction.
    """
    from .specialhamiltoniantk import threebandtmdc
    return threebandtmdc.three_band_tmdc_multilayer(layers,t_perp,
            stacking=stacking,model=model,functional=functional,soc=soc,
            onsite=onsite,vdw_gap=vdw_gap,fermi=fermi,interlayer=interlayer)





def NbSe2(**kwargs):
    return TMDC_MX2(**kwargs,
            tij=[0.02126916,  0.08462639,  0.00504899, -0.00906057, -0.00572983])

def TaS2(**kwargs):
    return TMDC_MX2(**kwargs,
             tij=[ 0.05525963, 0.08784492, -0.00185766, -0.01204535 ,0.00220995])


def TaS2_SOC(**kwargs):
    return TMDC_MX2(**kwargs,soc=-0.5451483039554,
             tij=[0.05901736,0.10243251,-0.00172311,-0.00993678,0.00459015])



def TMDC_MX2(soc=0.0,cdw=0.0,g=None,tij=[1.0],
              drcdw = np.array([0.,0.,0.]), # shift in the CDW profile
              normalize=True,write=None):
    """Return the Hamiltonian of a monolayer MX2 with one band per spin on
    the triangular lattice, half filled, with the hoppings tij to the first,
    second... neighbors, an Ising spin-orbit coupling soc in units of the
    first of them, and a 3x3 charge density wave of amplitude cdw. With
    normalize=True the largest hopping is one.

    g is another cell of the triangular lattice, or the lattice turned by an
    angle, and with cdw it needs the 3x3 period. The charge density wave
    turns with the crystal, and the sign of the spin-orbit coupling is fixed
    in space (specialhopping.phase_C3)

    The level of half filling is found on a k-mesh (see
    specialhamiltoniantk/fillingmesh.py), and it is off by less than 0.01 of
    the largest hopping in NbSe2, TaS2 and TaS2_SOC"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if g is None: 
        g = geometry.triangular_lattice()  # triangular lattice
        if cdw!=0.0: g = g.get_supercell(3,store_primal=True)
    tij = np.array(tij)
    if normalize: tij = tij/np.max(np.abs(tij)) # normalize
    h = g.get_hamiltonian(is_multicell=True,has_spin=False,tij=tij)
    ## Now add the SOC if necessary
    if soc!=0.0: # add the SOC
        h.turn_spinful() # turn spinful
        d = g.neighbor_distances()[1]
        d = 1.0
        hsoc = tij[0]*soc*SOC_TMDC(g=h.geometry,d=d) # hamiltonian with SOC
        h = h + hsoc # add the two Hamiltonians
    if cdw!=0.0: # add the CDW
        g0 = geometry.triangular_lattice()  # triangular lattice
        # turned to the first-neighbor bonds of the crystal
        gb = h.geometry
        cells = specialhopping.cells_within(gb,1.1)
        dr = np.concatenate([gb.replicas(d=d) for d in cells]) - gb.r[0]
        dr = dr[np.argmin(np.abs(np.linalg.norm(dr,axis=1)-1.))]
        angle = np.degrees(np.arctan2(dr[1],dr[0]))
        angle = (angle+30.)%60. - 30. # the lattice has a sixfold axis
        g0 = g0.rotate(-angle) # rotate is clockwise
        g0 = g0.supercell(3) # create a supercell
        from . import potentials
        b1 = geometry.get_reciprocal(g0.a1,g0.a2,g0.a3)[0]
        if not potentials._cn_is_periodic(gb,6,b1):
            raise ValueError("the charge density wave has a 3x3 period, and "
                    "the cell of g does not; use a cell that has it, as "
                    "g.get_supercell(3)")
        # the six wave vectors are the shortest reciprocal vectors of the
        # 3x3 cell, b1 of g0 rotated by multiples of 60 degrees. When this
        # was written cnpot took a modulus, 2/sqrt(3) times 2pi/|a1|, and
        # angle=pi/6 turned the star onto the reciprocal vectors; cnpot now
        # takes the vector k*b1 itself, so k=1 and no rotation give the same
        # potential
        f0 = potentials.commensurate_potential(g0,n=6,k=1.)
        f0 = f0.normalize()*cdw
        f0 = f0.set_average(0.)
        # the wave is centered on the triangle of sites closest to (0.1,0.1),
        # looked for in the whole crystal and not only in the cell of g: it
        # has a corner at the closest site, and its center is at 1/sqrt(3)
        # from it, at 30 degrees from the bonds
        r0 = np.array([.1,.1,0.])
        near = np.min(np.linalg.norm(gb.r-r0,axis=1)) # closest in the cell
        cells = specialhopping.cells_within(gb,2.*near+.1)
        rs = np.concatenate([gb.replicas(d=d) for d in cells])
        rs = rs[np.argmin(np.linalg.norm(rs-r0,axis=1))] # closest site
        phi = np.radians(angle + 30. + 60.*np.arange(6))
        rc = rs + np.array([np.cos(phi),np.sin(phi),0.*phi]).T/np.sqrt(3.)
        rc = rc[np.argmin(np.linalg.norm(rc-r0,axis=1))]
        rc = rc - np.array(drcdw) # add the shift
        f = lambda r: f0(r-rc)
        if write: h.geometry.write_profile(f)
        h.add_onsite(f)
    h.set_filling(.5,nk=filling_mesh(h.geometry)) # half filling
    h = h.get_dense() # dense Hamiltonian
#    h = h.supercell(4)
#    m = np.array(h.intra.todense()).reshape(h.intra.shape[0]**2)
    return h
    



def triangular_pi_flux(g=None,**kwargs):
    """Return the pi-flux Hamiltonian of the triangular lattice: zero flux
    through the up triangles and pi through the down ones, so pi through
    each primitive cell, on a cell of twice the sites of g, the one-site
    lattice by default. Both fluxes are invariant under time reversal, and
    the bands touch at Dirac points at zero energy.

    The hoppings of phase_C3 carry phases of +-pi/2 that put -pi/2 and
    +pi/2 through the two kinds of triangle; a uniform field of one flux
    quantum through every two sites, pi/2 per triangle, brings them to 0
    and pi. The hoppings are complex in this gauge, the fluxes are not."""
    if g is None: # no geometry given
        g = geometry.triangular_lattice() # geometry of a triangular lattice
    g = g.supercell((2,1)) # create a supercell with 2 atoms
    ft = specialhopping.phase_C3_matrix(g,phi=.5)
    h = g.get_hamiltonian(mgenerator=ft,is_multicell=True,**kwargs) # return the Hamiltonian
    # it used to call add_peierls(2*pi/sqrt(3)), a field 2 pi times too
    # large whose gauge is not periodic on the cell
    # one flux quantum per two sites, pi/2 per triangle
    h.add_periodic_peierls(len(g.r)//2)
    return h



def excitonic_bilayer(gap=0.0,g=None):
    """Return the Hamiltonian for a bilayer system for an excitonic system"""
    from .geometry import get_geometry
    g0 = get_geometry(g) # get the geometry
    h0 = g0.get_hamiltonian(has_spin=False) # spinless
    hv = h0.copy() # valence
    hc = h0.copy() # conduction
    fermiv = hv.get_fermi4filling(1.0,nk=40) # fermi for valence
    fermic = hc.get_fermi4filling(0.0,nk=40) # fermi for conduction
    gv = g0.copy() # valence geometry
    gc = g0.copy() # conduction geometry
    gv = gv + np.array([0.,0.,-1]) # valence
    gc = gc + np.array([0.,0.,1]) # conduction
    g = gv + gc # add geometries
    def tij(r1,r2):
        dr = r1 - r2
        dr2 = dr.dot(dr)
        if 0.99<dr2<1.01: return np.sign(r1[2])
        return 0.0
    h = g.get_hamiltonian(tij=tij,has_spin=False) # no spin
    def fons(r):
        if r[2]>0.0: return -fermiv - gap/2.
        else: return fermiv + gap/2
    h.add_onsite(fons)
    return h



def FeSe_GXY(nem=0.,**kwargs):
    """Return the Hamiltonian of FeSe, a bandstructure
    displaying two pockets"""
    g = geometry.square_lattice() # cubic lattice
#    h = g.get_hamiltonian(tij=[1.,3.],**kwargs) 
    h = g.get_hamiltonian(tij=[1.,-0.4,0.4],**kwargs) 
#    h.add_onsite(-5.)
    h.add_onsite(-2.5)
    v = np.array([1.,0.,0.]) # nematic vector
    v = v/np.sqrt(v.dot(v))
#    h.remove_spin()
    def fnem(dr):
        if dr.dot(dr)>1e-2: dr = dr/np.sqrt(dr.dot(dr)) # unitary vector
        else: return 1.0 # same site
        o = 1. - nem*(dr.dot(v)**2-0.5) # return 
        return o
    if np.abs(nem)>0.:
      h.add_strain(fnem, mode="directional")
    h = h.get_dense()
    return h


FeSe = FeSe_GXY


def FeSe_GM(nem=0.,**kwargs):
    """Return the Hamiltonian of FeSe, a bandstructure
    displaying two pockets, one at G and one at M"""
    g = geometry.square_lattice() # cubic lattice
    h = g.get_hamiltonian(tij=[1.,3.],**kwargs) 
    h.add_onsite(-2.5)
    if nem==0.: return h
    v = np.array([1.,0.,0.]) # nematic vector
    v = v/np.sqrt(v.dot(v))
#    h.remove_spin()
    def fnem(dr):
        if dr.dot(dr)>1e-2: dr = dr/np.sqrt(dr.dot(dr)) # unitary vector
        else: return 1.0 # same site
        o = 1. - nem*(dr.dot(v)**2-0.5) # return 
        return o
    if np.abs(nem)>0.:
      h.add_strain(fnem, mode="directional")
    h = h.get_dense()
    return h


from .specialhamiltoniantk.highorderTI import square_2OTI
from .specialhamiltoniantk.highorderTI import chain_1OTI
from .specialhamiltoniantk.topologicalheavyfermion import topological_heavy_fermion_1d
from .specialhamiltoniantk.TI import QSH3D_film


from .specialhamiltoniantk.decorated import decorated_triangular


# altermagnetism
from .specialhamiltoniantk.altermagnets import square_altermagnet

# X-wave (p, d, f, g, i) collinear magnets, Ezawa arXiv:2411.16036
from .specialhamiltoniantk.xwave import xwave_magnet
from .specialhamiltoniantk.xwave import pwave_magnet
from .specialhamiltoniantk.xwave import dwave_altermagnet
from .specialhamiltoniantk.xwave import fwave_magnet
from .specialhamiltoniantk.xwave import gwave_altermagnet
from .specialhamiltoniantk.xwave import iwave_altermagnet
