from __future__ import print_function
from __future__ import division
from .helptk import get_docstring
from scipy.sparse import csc_matrix,bmat,csr_matrix
import scipy.linalg as lg
import scipy.sparse.linalg as slg
import numpy as np
from . import ldos
from . import operators
from . import inout
from . import superconductivity
from . import kanemele 
from . import magnetism
from . import checkclass
from . import extract
from . import multicell
from . import spectrum
from . import kekule
from . import algebra
from . import groundstate
from . import rotate_spin
from . import topology
from . import ldos
from . import bandstructure
from . import increase_hilbert
from .meanfield import Vinteraction
from .meanfield import Vinteraction_kpm
from .meanfield import SzSz,SxSx,SySy,Jinteraction,VJinteraction
from .sctk import dvector
from .algebratk import hamiltonianalgebra
from .bandstructure import get_bands_nd

from scipy.sparse import coo_matrix,bmat,csc_matrix
from .rotate_spin import sx,sy,sz
from .increase_hilbert import get_spinless2full,get_spinful2full
from . import tails
from scipy.sparse import diags as sparse_diag
import pickle
from .htk import mode as hamiltonianmode
from .htk import symmetry
from .check import require_hermitian,require_hermitian_term, \
        require_every_bond

optimal = False


# method= of get_magnon_bands: name -> (module, function) that computes the
# bands, imported only when the method is used
_MAGNON_BAND_METHODS = {"rpa": ("chi","magnon_bands"),
        "pair": ("chi","pair_magnon_bands"),
        "tdhf": ("bse","magnon_bands_tdhf")}


def get_magnon_band_methods():
    """Every value method= of get_magnon_bands accepts"""
    return sorted(_MAGNON_BAND_METHODS)


def magnon_band_method(method):
    """Refuse an unknown method= of get_magnon_bands and return its
    canonical spelling, in any case"""
    from . import keywords
    method = keywords.canonical(method,_MAGNON_BAND_METHODS)
    if method not in _MAGNON_BAND_METHODS:
        raise ValueError("method must be one of %s, got %r"%(", ".join(
            repr(m) for m in get_magnon_band_methods()),method))
    return method


def _mean_field_scf_result(scf,return_total_energy):
    """Shared tail for the get_*_mean_field_hamiltonian wrappers below:
    SzSz/SxSx/SySy return the NotImplemented sentinel (not an SCF object)
    for spinless/BdG Hamiltonians, which must be checked before touching
    scf.converged. A loop that did not converge raises
    MeanFieldConvergenceError (scftk/convergence.py)."""
    if scf is NotImplemented:
        if return_total_energy: return (None,None)
        else: return None
    from .scftk.convergence import require_converged
    require_converged(scf) # raise if the loop did not converge
    if return_total_energy:
        return (scf.hamiltonian,scf.total_energy)
    else: return scf.hamiltonian

class Hamiltonian():
    """ Class for a hamiltonian """
    has_orbital_field = False # whether the hoppings carry a Peierls phase
    orbital_phases = [] # those phases, see peierls.add_phase_of
    loop_terms = None # the mean-field loops a sum was made of, see
    # algebratk.loopterms.get_terms
    def _require_no_orbital_field(self,name,*amplitudes):
        """Refuse a hopping term on hoppings that carry a Peierls phase,
        since the term would have none and its flux would be wrong. A term
        whose amplitudes are all zero adds nothing and is accepted"""
        if self.has_orbital_field and any(np.any(a) for a in amplitudes):
            raise ValueError(name+" is a hopping, and it would have no "
                "Peierls phase in a Hamiltonian with an orbital magnetic "
                "field. Add it before the field (add_peierls, "
                "add_periodic_peierls, add_inplane_bfield)")
    def __add__(self,h):  return hamiltonianalgebra.add(self,h)
    def __rmul__(self,h):  return hamiltonianalgebra.rmul(self,h)
    def __mul__(self,h):  return hamiltonianalgebra.mul(self,h)
    def __neg__(self):  return (-1)*self
    def __sub__(self,a):  return self + (-a)
    def spinless2full(self,m,**kwargs):
        """Transform a spinless matrix in its full form"""
        return get_spinless2full(self,**kwargs)(m) # return
    def spinful2full(self,m):
        """Transform a spinless matrix in its full form"""
        return get_spinful2full(self)(m) # return
    def kchain(self,k=0.):
        return kchain(self,k=k)
    def get_fermi_surface(self,**kwargs):
        return spectrum.fermi_surface(self,**kwargs)
    def get_multi_fermi_surface(self,**kwargs):
        return spectrum.multi_fermi_surface(self,**kwargs)
    def get_eigenvectors(self,**kwargs):
        from .htk.eigenvectors import get_eigenvectors
        return get_eigenvectors(self,**kwargs)
    def get_average_spin_splitting(self,**kwargs):
        from .fermisurfacetk.spinsplitting import average_spin_splitting
        return average_spin_splitting(self,**kwargs)
    def get_spin_splitting_density(self,**kwargs):
        from .fermisurfacetk.spinsplitting import spin_splitting_density
        return spin_splitting_density(self,**kwargs)
    def get_spin_splitting_vs_energy(self,**kwargs):
        from .fermisurfacetk.spinsplitting import spin_splitting_vs_energy
        return spin_splitting_vs_energy(self,**kwargs)
    def get_gf(self,**kwargs):
        from .htk.green import get_gf
        return get_gf(self,**kwargs)
    def modify_hamiltonian_matrices(self,f,**kwargs):
        """Modify all the matrices of a Hamiltonian"""
        modify_hamiltonian_matrices(self,f,**kwargs)
    def add_strain(self,fs,**kwargs):
        from .strain import add_strain
        add_strain(self,fs,**kwargs) 
    def remove_pairing(self):
        superconductivity.remove_pairing(self)
    def remove_sites(self,store):
        """Keep only the sites where store is 1 (or True), one entry per
        site, with every component of them, spin and electron-hole"""
        from . import sculpt
        from .algebratk.matrixcrop import crop_matrix
        from .htk.supercell import map_interaction
        store = np.array(store,dtype=int)
        ns = len(self.geometry.r) # number of sites
        # checked first, so that a call that raises changes nothing
        if len(store)!=ns:
            raise ValueError("remove_sites needs one entry per site, "
                    +str(ns)+", and got "+str(len(store)))
        # the components of a site are consecutive, in the Hamiltonian and
        # in the interaction
        def f(m): return crop_matrix(m,np.repeat(store,m.shape[0]//ns))
        self.geometry = sculpt.remove_sites(self.geometry,store)
        self.modify_hamiltonian_matrices(f) # modify all the matrices
        map_interaction(self,lambda v: {d:f(m) for d,m in v.items()})
    def get_filling(self,**kwargs):
        """Get the filling of a Hamiltonian at this energy"""
        return spectrum.get_filling(self,**kwargs) # eigenvalues
    def get_kdos(self,**kwargs):
        from . import kdos
        return kdos.surface_kdos(self,**kwargs)
    def project_interactions(self,**kwargs):
        """Project interactions"""
        from .interactions.vijkl import Vijkl
        return Vijkl(self,**kwargs)
    def reduce(self):
        return hamiltonianmode.reduce_hamiltonian(self)

    def full2profile(self,x,**kwargs):
        """Transform a 1D array in the full space to the spatial basis"""
        from .htk.matrixcomponent import full2profile
        return full2profile(self,x,**kwargs)

    def get_chern(h,**kwargs):
        """Chern number, see topology.chern. operator= is not checked to
        commute with H: one that commutes gives the Chern number of each
        of its sectors, weighted by its eigenvalue, one that does not the
        integral of the operator-weighted Berry curvature, well defined
        but not quantized (the valley Chern number of
        examples/2d/valley_chern)"""
        return topology.chern(h,**kwargs)

    def get_composite_fermion_hamiltonian(h,filling,**kwargs):
        """Composite fermions of a fractional filling by flux attachment:
        a magnetic supercell with the Fermi level in the gap above the
        filled composite fermion bands, see compositefermion.py"""
        from . import compositefermion
        return compositefermion.composite_fermion_hamiltonian(h,filling,
                **kwargs)

    def get_composite_fermion_gap(h,filling,**kwargs):
        """Gap of the composite fermions above their filled bands,
        negative when the bands overlap, see compositefermion.py"""
        from . import compositefermion
        return compositefermion.composite_fermion_gap(h,filling,**kwargs)

    def get_composite_fermion_hall(h,filling,**kwargs):
        """Hall conductivity, in e^2/h, of the composite fermion state of a
        fractional filling, C/(1+nflux*C), see compositefermion.py"""
        from . import compositefermion
        return compositefermion.composite_fermion_hall(h,filling,**kwargs)

    def get_berry_curvature(h,**kwargs):
        """Berry curvature map, see topology.get_berry_curvature_master.
        operator= gives the operator-weighted curvature and is not checked
        to commute with H, see topology.chern"""
        return topology.get_berry_curvature(h,**kwargs)

    def get_anomalous_hall_conductivity(h,**kwargs):
        """Fermi-sea anomalous Hall conductivity of a 2D or 3D metal or
        insulator, in units of e^2/h (2D) or e^2/h per unit length (3D),
        see topologytk/anomaloushall.py"""
        return topology.anomalous_hall_conductivity(h,**kwargs)

    def get_berry_curvature_path(h,**kwargs):
        """Berry curvature along a k-path, see topology.get_berry_curvature_path"""
        return topology.get_berry_curvature_path(h,**kwargs)

    def get_spin_chern(h,**kwargs):
        """Spin Chern number (C_+ - C_-)/2 of the occupied states split by
        the sign of P s_z P, see topologytk/topologicalsector.py"""
        from .topologytk.topologicalsector import spin_chern
        return spin_chern(h,**kwargs)

    def get_mirror_chern(h,**kwargs):
        """Mirror Chern number (C_{+i} - C_{-i})/2 for the mirror z -> -z,
        see topologytk/topologicalsector.py"""
        from .topologytk.topologicalsector import mirror_chern
        return mirror_chern(h,**kwargs)

    def get_bott_index(h,**kwargs):
        """Bott index of a periodic supercell at k=0, the Chern number of a
        disordered sample, see topologytk/bott.py"""
        from .topologytk.bott import bott_index
        return bott_index(h,**kwargs)

    def get_kpm_chern_marker(h,**kwargs):
        """Local Chern marker of a flake from the KPM projector, at a cost
        linear in the number of sites, see topologytk/kpmchern.py"""
        from .topologytk.kpmchern import kpm_chern_marker
        return kpm_chern_marker(h,**kwargs)

    def get_orbital_magnetization(h,**kwargs):
        """Total orbital magnetization of a finite flake, from a Chebyshev
        expansion at a cost linear in the number of orbitals, or from the
        eigenstates, see topologytk/orbitalmagnetization.py"""
        from .topologytk.orbitalmagnetization import orbital_magnetization
        return orbital_magnetization(h,**kwargs)

    def get_multipole_chiral_number(h,**kwargs):
        """Multipole chiral number N_xy of a supercell of a chiral-symmetric
        two-dimensional insulator, see topologytk/multipolechiral.py"""
        from .topologytk.multipolechiral import multipole_chiral_number
        return multipole_chiral_number(h,**kwargs)

    def get_spin_bott_index(h,**kwargs):
        """Spin Bott index (B_+ - B_-)/2 of a periodic supercell at k=0, with
        the occupied states split by the sign of P s_z P, see
        topologytk/bott.py"""
        from .topologytk.bott import spin_bott_index
        return spin_bott_index(h,**kwargs)

    def get_winding_number(h,**kwargs):
        """Winding number of a one-dimensional Hamiltonian with a chiral
        symmetry, see topology.winding_number"""
        return topology.winding_number(h,**kwargs)

    def get_wannier_sector_polarization(h,**kwargs):
        """Polarization of a sector of the Wannier bands, from the nested
        Wilson loop, see topologytk/nestedwilson.py"""
        return topology.wannier_sector_polarization(h,**kwargs)

    def get_quadrupole_moment(h,**kwargs):
        """Quadrupole moment q_xy from the nested Wilson loop, see
        topologytk/nestedwilson.py"""
        return topology.quadrupole_moment(h,**kwargs)

    def get_symmetry_eigenvalues(h,op,k,**kwargs):
        """Eigenvalues of a point-group operation on the occupied states at
        an invariant momentum, see topologytk/symmetryeigenvalues.py"""
        return topology.symmetry_eigenvalues(h,op,k,**kwargs)

    def get_chern_mod_n(h,**kwargs):
        """Chern number modulo n from the C_n eigenvalues of the occupied
        states, see topologytk/symmetryeigenvalues.py"""
        return topology.chern_mod_n(h,**kwargs)

    def get_corner_charge(h,**kwargs):
        """Fractional corner charge of a C_n-symmetric insulator from its
        rotation invariants, see topologytk/symmetryeigenvalues.py"""
        return topology.corner_charge(h,**kwargs)

    def get_z4_indicator(h,**kwargs):
        """Z4 symmetry indicator of a three-dimensional insulator with
        inversion, see topologytk/symmetryeigenvalues.py"""
        return topology.z4_indicator(h,**kwargs)

    def get_parity_z2(h,**kwargs):
        """Fu-Kane Z2 invariant from the inversion eigenvalues at the
        time-reversal-invariant momenta, see topologytk/symmetryeigenvalues.py"""
        return topology.parity_z2(h,**kwargs)

    def get_quantum_geometric_tensor(h,**kwargs):
        """Multiband (non-Abelian) quantum geometric tensor at a single
        k-point, see topologytk/qgt.py for the formula and references"""
        return topology.quantum_geometric_tensor(h,**kwargs)

    def get_quantum_metric(h,**kwargs):
        """Quantum metric (symmetric part of the quantum geometric
        tensor) at a single k-point"""
        return topology.quantum_metric(h,**kwargs)

    def get_optical_conductivity(h,**kwargs):
        """Frequency-dependent (optical) conductivity tensor
        sigma_ab(omega) in the Kubo-Greenwood formalism, see
        conductivity.py for the formula and conventions"""
        from . import conductivity
        return conductivity.optical_conductivity(h,**kwargs)

    def get_dielectric_function(h,**kwargs):
        """Relative dielectric tensor epsilon_ab(w) = eps_inf delta_ab +
        i sigma_ab(w)/(epsilon_0 w) from the optical conductivity (any
        integration=, "kpm" included), see conductivity.dielectric_function"""
        from . import conductivity
        return conductivity.dielectric_function(h,**kwargs)

    def get_dc_conductivity(h,**kwargs):
        """DC conductivity tensor of a large sparse Hamiltonian by the
        Kubo-Bastin formula with a Chebyshev double expansion, including
        the Hall conductivity, see conductivitytk/kpmkubo.py"""
        from .conductivitytk import kpmkubo
        return kpmkubo.dc_conductivity(h,**kwargs)

    def get_shg_conductivity(h,**kwargs):
        """Second-harmonic conductivity sigma_abc(2w;w,w), see
        conductivity.shg_conductivity for the formula and conventions"""
        from . import conductivity
        return conductivity.shg_conductivity(h,**kwargs)

    def get_shg_susceptibility(h,**kwargs):
        """Second-harmonic susceptibility chi_abc(2w;w,w) in nm^(4-d)/V,
        see conductivity.shg_susceptibility"""
        from . import conductivity
        return conductivity.shg_susceptibility(h,**kwargs)

    def get_nonlinear_conductivity(h,**kwargs):
        """n-th order conductivity sigma_{b a1..an}(w1..wn) at any order and
        tuple of frequencies, see conductivity.nonlinear_conductivity"""
        from . import conductivity
        return conductivity.nonlinear_conductivity(h,**kwargs)

    def get_nonlinear_susceptibility(h,**kwargs):
        """n-th order susceptibility chi^(n) in SI units, see
        conductivity.nonlinear_susceptibility"""
        from . import conductivity
        return conductivity.nonlinear_susceptibility(h,**kwargs)

    def get_nonlinear_dc_conductivity(h,**kwargs):
        """dc nonlinear conductivity of a metal in powers of the relaxation
        time, see conductivity.nonlinear_dc_conductivity"""
        from . import conductivity
        return conductivity.nonlinear_dc_conductivity(h,**kwargs)

    def get_berry_curvature_dipole(h,**kwargs):
        """Berry curvature dipole of the Fermi surface, see
        conductivity.berry_curvature_dipole"""
        from . import conductivity
        return conductivity.berry_curvature_dipole(h,**kwargs)

    def get_shift_current(h,**kwargs):
        """Shift-current conductivity of the bulk photovoltaic effect, see
        conductivity.shift_current"""
        from . import conductivity
        return conductivity.shift_current(h,**kwargs)

    def get_injection_current(h,**kwargs):
        """Injection rate of the bulk photovoltaic effect, see
        conductivity.injection_current"""
        from . import conductivity
        return conductivity.injection_current(h,**kwargs)

    def get_excitonic_optical_conductivity(h,**kwargs):
        """Optical conductivity with excitons, from the Tamm-Dancoff BSE,
        see conductivity.excitonic_optical_conductivity"""
        from . import conductivity
        return conductivity.excitonic_optical_conductivity(h,**kwargs)

    def get_excitonic_shg_conductivity(h,**kwargs):
        """Second-harmonic conductivity with excitons, from the
        Tamm-Dancoff BSE, see conductivity.excitonic_shg_conductivity"""
        from . import conductivity
        return conductivity.excitonic_shg_conductivity(h,**kwargs)

    def get_excitonic_shg_susceptibility(h,**kwargs):
        """Second-harmonic susceptibility with excitons, in nm^(4-d)/V,
        see conductivity.excitonic_shg_susceptibility"""
        from . import conductivity
        return conductivity.excitonic_shg_susceptibility(h,**kwargs)

    def get_nonlinear_drude_conductivity(h,**kwargs):
        """l-th order nonlinear Drude conductivity sigma^{x^l1 y^l2 ; b},
        whose lowest nonvanishing order measures the X-wave index of a
        collinear magnet, see conductivity.py for the formula"""
        from . import conductivity
        return conductivity.nonlinear_drude_conductivity(h,**kwargs)

    def get_nonlinear_drude_components(h,l,**kwargs):
        """Every component of the l-th order nonlinear Drude conductivity"""
        from . import conductivity
        return conductivity.nonlinear_drude_components(h,l,**kwargs)

    def get_nonlinear_drude_orders(h,**kwargs):
        """X-wave selection-rule sweep of the nonlinear Drude spin
        conductivity over orders l = 0..lmax"""
        from . import conductivity
        return conductivity.nonlinear_drude_orders(h,**kwargs)

    def get_drude_weight(h,**kwargs):
        """Drude (intraband) weight tensor, the sum-rule weight minus the
        interband weight, see conductivity.py"""
        from . import conductivity
        return conductivity.drude_weight(h,**kwargs)

    def get_sum_rule_weight(h,**kwargs):
        """Diamagnetic weight tensor W entering the optical f-sum rule
        int Re sigma_aa(omega) domega = pi*W_aa, see conductivity.py"""
        from . import conductivity
        return conductivity.sum_rule_weight(h,**kwargs)

    def get_superfluid_weight(h,**kwargs):
        """Superfluid weight (superfluid stiffness) tensor of a BdG
        Hamiltonian, see sctk/superfluidweight.py for the formula"""
        from . import superfluid
        return superfluid.superfluid_weight(h,**kwargs)

    def get_bkt_temperature(h,**kwargs):
        """Berezinskii-Kosterlitz-Thouless temperature of a 2d BdG
        Hamiltonian, from the superfluid weight. memory= is the budget in
        GB (default 2) for the k-points kept during the bisection"""
        from . import superfluid
        return superfluid.bkt_temperature(h,**kwargs)

    def get_entanglement_entropy(h,**kwargs):
        """Entanglement entropy of a real-space region, from the
        one-particle correlation matrix (Peschel's method), see
        entanglement.py"""
        from . import entanglement
        return entanglement.entanglement_entropy(h,**kwargs)

    def get_entanglement_spectrum(h,**kwargs):
        """Entanglement spectrum (single-particle entanglement
        Hamiltonian eigenvalues) of a real-space region, see
        entanglement.py"""
        from . import entanglement
        return entanglement.entanglement_spectrum(h,**kwargs)

    def get_chi(self,**kwargs):
        """Bare response chi_AB(q,w), the charge by default. At w>0 the
        response at q holds the excitations of momentum -q, see
        chitk.chiAB.chiAB_q"""
        from . import chi
        return chi.chiAB_trace(self,**kwargs)
    def get_kpm_chi(self,**kwargs):
        """Dynamical response chi_AB(q,w) of the total operators A and B
        from a Chebyshev double expansion, for large sparse Hamiltonians,
        with the sign and gauge of get_chi, see chitk/kpmchi.py"""
        from .chitk.kpmchi import kpm_chi
        return kpm_chi(self,**kwargs)
    def get_spinchi_ladder(self,**kwargs):
        """Spin-spin response function with ladder operators.

        With RPA=True (the default) an interaction that couples each site
        only to itself (a Hubbard U) is dressed with the site-basis
        vertex, together with the charge and Sz when the state does not
        conserve Sz (a moment that is not along z, or a spin-orbit
        coupling). An
        interaction that couples
        different sites, density-density or exchange, has a Fock rung on
        the electron-hole pair index that vertex has no place for, so the
        response is summed in the pair basis instead (chitk.pairchi), with
        the same keyword arguments and defaults; see
        chitk.spinchi._use_pair_basis. At w>0 the response at q holds the
        excitations of momentum -q, see chitk.chiAB.chiAB_q."""
        from . import chi
        return chi.spinchi_ladder(self,**kwargs)
    def get_spinchi_full(self,**kwargs):
        """Full spin-spin response function.

        With RPA=True (the default) an interaction that couples each site
        only to itself (a Hubbard U) is dressed in the spin and the
        charge of every site together, and on a Nambu Hamiltonian in the
        onsite pairing too, so that the response is the derivative of the
        mean-field loop; see chitk.spinchi.spinchi_full. An
        interaction that couples
        different sites, density-density or exchange, is summed in the
        pair basis instead (chitk.pairchi), with the same keyword
        arguments and defaults; see chitk.spinchi._use_pair_basis. At w>0
        the response at q holds the excitations of momentum -q, see
        chitk.chiAB.chiAB_q."""
        from . import chi
        return chi.spinchi_full(self,**kwargs)
    def get_iets_ldos(self,**kwargs):
        """Spatially resolved IETS at a certain energy"""
        from . import chi
        return chi.get_iets_ldos(self,**kwargs)
    def get_qdos_iets(self,**kwargs):
        """Momentum resolved spin response along a q-path, whose peaks
        are the spin excitations of momentum q, see
        chitk.spinchi.get_qdos_iets"""
        from . import chi
        return chi.get_qdos_iets(self,**kwargs)
    def get_rpa_kernel_poles(self,**kwargs):
        """Return the poles of the RPA kernel 1 - U*chi(q,omega), i.e. the
        frequencies of the collective modes/instabilities of the
        interacting response function, for the V and the operators of
        the call. A superconducting Nambu Hamiltonian is refused, see
        chitk.channelchi.refuse_pole_scan"""
        from . import chi
        return chi.rpa_kernel_poles(self,**kwargs)
    def get_magnon_bands(self,method="rpa",**kwargs):
        """Return the magnon bands of a magnetic mean-field state, scanned
        along a q-path.

        method="rpa" (the default) takes the poles of the spin RPA kernel
        (the Sx,Sy,Sz channel used by get_spinchi_full/get_iets_ldos) on a
        frequency grid, and works for metals as well as insulators. For an
        interaction that couples each site only to itself (a Hubbard U)
        the kernel is the one of the spin and the charge of every site
        together, and the zeros whose mode is mostly spin are returned:
        the transverse magnons, and the longitudinal modes of a
        magnetized state in which the spin moves more than the charge
        (chitk.spinchi.magnon_bands);
        for one that couples different sites it is the pair-basis
        ladder of method="pair", with the broadening and k-mesh defaults
        of "rpa" and 100 frequencies from 0 to 3 times the hopping (see
        chitk.spinchi._use_pair_basis).

        method="pair" sums the same ladder as "rpa" but in the basis of
        the interaction's pair index, where the rung of a neighbour-shell
        density-density interaction actually lives. It keeps the frequency
        scan and the metal support of "rpa" and gains the interaction
        coverage of "tdhf"; see chitk.pairchi.

        method="tdhf" solves the time-dependent Hartree-Fock (Bethe-
        Salpeter) problem in the spin-flip electron-hole pair basis
        instead, which is where that rung belongs: it handles any
        density-density interaction, onsite or not, and has an exact
        Goldstone mode at Q=0 (check it with get_goldstone_residual).

        "pair" and "tdhf" both take an EXCHANGE interaction too, when the
        SCF recorded its spin channels in H.Vchannels: the Sx Sx and Sy Sy
        channels carry the transverse part J/2 (S+_i S-_j + h.c.), which
        h.V alone does not have. An Ising h.V with no H.Vchannels, e.g. a
        hand-built matrix, raises ValueError, since nothing says whether
        that transverse part belongs to it (SzSz, SxSx and SySy record
        theirs, as an anisotropic exchange). The three methods sum over
        the k-mesh the mean field was converged on, h.nk, when nk is not
        given, and raise ValueError for another nk, since the Goldstone
        mode is exact on that mesh only. "tdhf" needs by default a gapped
        reference -- pass metal=True for an itinerant magnet, which decides the occupied and empty sets per
        k-point instead. For "tdhf" and "pair", and for "rpa" with an
        interaction between sites, channel= picks the spin-flip channel:
        "acoustic" (the default, with the Goldstone mode), "exchange" (the
        other one, with the gapped exchange mode of a ferrimagnet), "both"
        or "all" (the whole pair basis). The frequency scans of "pair" and
        "rpa" read the names at positive frequency, and their default
        grids go from zero to 3 times the largest hopping, for "pair" and
        for "rpa" with an interaction between sites. See
        bsetk.spinflip.magnon_bands_tdhf and chitk.pairchi.pair_rpa_poles."""
        import importlib
        module,name = _MAGNON_BAND_METHODS[magnon_band_method(method)]
        module = importlib.import_module("."+module,__package__)
        return getattr(module,name)(self,**kwargs)
    def get_transverse_spinchi(self,**kwargs):
        """RPA spin response computed in the basis of the
        interaction's PAIR index rather than of sites, which is what lets
        it carry a neighbour-shell density-density interaction -- the one
        the site-basis RPA maps to exactly zero. An exchange interaction
        is carried as well, through the spin channels the SCF records in
        H.Vchannels. Needs no gap, and returns a frequency-resolved chi,
        the tensor of (Sx,Sy,Sz) of every site. q=None is the local
        response, the average over the q of the k-mesh, each dressed on its
        own. At w>0 the response at q holds the excitations of momentum -q,
        so the magnon that get_magnon_bands gives at q is in the response at
        -q. See chi.transverse_spinchi and chitk.pairchi"""
        from . import chi
        return chi.transverse_spinchi(self,**kwargs)
    def get_magnon_energies(self,**kwargs):
        """Return the magnon energies at a single momentum q, from the
        spin-flip channel of the Bethe-Salpeter equation, see
        bsetk.spinflip.magnon_energies; channel= as in
        get_magnon_bands(method="tdhf")"""
        from . import bse
        return bse.magnon_energies(self,**kwargs)
    def get_magnon_chern(self,**kwargs):
        """Return the Chern number of a group of magnon bands of
        time-dependent Hartree-Fock on this magnetic mean field, on a mesh
        of Q; see bsetk/topology.py (magnon_chern and mode_chern)"""
        from . import bse
        return bse.magnon_chern(self,**kwargs)
    def get_magnon_thermal_hall(self,**kwargs):
        """Return the thermal Hall conductivity kappa_xy of the magnons of
        time-dependent Hartree-Fock on this magnetic mean field, at the
        temperatures T, with the curvature of the Casida metric and the
        magnon at the center of the electron-hole pair, summed over
        the bound magnons of the two spin-flip channels; see
        bsetk/thermalhall.py (magnon_thermal_hall)"""
        from . import bse
        return bse.magnon_thermal_hall(self,**kwargs)
    def get_goldstone_residual(self,**kwargs):
        """Return how far this magnetic mean field is from having a
        zero-energy magnon at Q=0, as the Goldstone theorem requires of
        any magnetic state without spin-orbit coupling. Zero up to the SCF
        tolerance; see bsetk.spinflip.goldstone_residual"""
        from . import bse
        return bse.goldstone_residual(self,**kwargs)
    def get_densitychi_RPA(self,**kwargs):
        """Density (charge) RPA response function for a V1/V2/V3/U/Vr
        neighbor-shell density-density interaction, by default the one of
        the mean-field loop of this Hamiltonian, so that the response is
        the derivative of the loop. An onsite U is dressed in the charge
        and the spin together, and on a Nambu Hamiltonian in the onsite
        pairing too, so that a superconductor conserves the charge, and an
        interaction between sites in the pair basis, with its Fock term. At w>0 the
        response at q holds the excitations of momentum -q; see
        chitk.densitychi.densitychi_RPA"""
        from . import chi
        return chi.densitychi_RPA(self,**kwargs)
    def get_plasmon_bands(self,**kwargs):
        """Return the plasmon/charge-order bands: the poles of the density
        RPA kernel for a V1/V2/V3/U/Vr neighbor-shell density-density
        interaction, scanned along a q-path, with the interaction of
        get_densitychi_RPA. A superconducting Nambu
        Hamiltonian is refused, see chitk.channelchi.refuse_pole_scan"""
        from . import chi
        return chi.plasmon_bands(self,**kwargs)
    def get_bse(self,**kwargs):
        """Return the solved Bethe-Salpeter (exciton) problem on top of
        this mean-field Hamiltonian, as a bsetk.solve.BSE object"""
        from . import bse
        return bse.get_bse(self,**kwargs)
    def get_exciton_energies(self,**kwargs):
        """Return the exciton energies from the Bethe-Salpeter equation
        solved on top of this mean-field Hamiltonian. The interaction
        defaults to the one the mean field was converged with (self.V);
        pass V explicitly for a different (e.g. screened) interaction"""
        from . import bse
        return bse.exciton_energies(self,**kwargs)
    def get_exciton_states(self,**kwargs):
        """Return (energies,amplitudes) of the excitons, the amplitudes
        being the electron-hole amplitudes A_vc(k) of each exciton"""
        from . import bse
        return bse.exciton_states(self,**kwargs)
    def get_exciton_binding_energies(self,**kwargs):
        """Return the exciton binding energies, i.e. how far below the
        lowest independent-particle transition each exciton lies"""
        from . import bse
        return bse.exciton_binding_energies(self,**kwargs)
    def get_screened_interaction(self,**kwargs):
        """Return the static RPA screened interaction W = eps^-1 v built
        from this Hamiltonian's own bands, as a ScreenedInteraction. Pass
        V= for the bare interaction to screen (it defaults to self.V, the
        one a mean field was converged with -- but note that a fitted
        Hubbard U is already screened and should not be screened again)"""
        from . import screening
        return screening.get_screened_interaction(self,**kwargs)
    def get_polarizability(self,**kwargs):
        """Return (qs,chi0), the static polarizability of this Hamiltonian
        on its k-mesh, in the orbital basis"""
        from . import screening
        return screening.get_polarizability(self,**kwargs)
    def get_exciton_bands(self,**kwargs):
        """Return the exciton bands E_X(Q): the Bethe-Salpeter energies at
        finite center-of-mass momentum, scanned along a q-path. Returns
        flat (qs,es) arrays, same convention as get_bands"""
        from . import bse
        return bse.exciton_bands(self,**kwargs)
    def get_exciton_chern(self,**kwargs):
        """Return the Chern number of a group of exciton bands of the
        Bethe-Salpeter equation on this mean field, on a mesh of Q; see
        bsetk/topology.py (exciton_chern and mode_chern)"""
        from . import bse
        return bse.exciton_chern(self,**kwargs)
    def get_exciton_kdos_bands(self,**kwargs):
        """Return the exciton density of states A(Q,w) along a q-path,
        projected with an operator on the electron or on the hole, as flat
        (qs,es,ds) arrays, same convention as get_kdos_bands"""
        from . import bse
        return bse.exciton_kdos_bands(self,**kwargs)
    def get_exciton_structure_factor(self,**kwargs):
        """Return the excitonic dynamical structure factor S(Q,w) along a
        q-path, as flat (qs,es,ss) arrays"""
        from . import bse
        return bse.exciton_structure_factor(self,**kwargs)
    def get_hopping_dict(self):
        """Return the dictionary with the hoppings"""
        return multicell.get_hopping_dict(self)

    def set_multihopping(self,mh):
        """Set a multihopping as the Hamiltonian. The hopping to -R has to
        be the adjoint of the one to R, unless this Hamiltonian is
        non-Hermitian"""
        require_hermitian_term(self,mh.get_dict(),"the set of hoppings")
        multicell.set_multihopping(self,mh)

    def get_wannier_hamiltonian(self,**kwargs):
        """Wannierize a subset of this Hamiltonian's bands (via wannierpy's
        pure-Python Wannier90 port) and return a new Hamiltonian in the
        resulting maximally-localized Wannier basis"""
        from .wanniertk.wannierize import get_wannier_hamiltonian
        return get_wannier_hamiltonian(self,**kwargs)
    @get_docstring(spectrum.set_filling)
    def set_filling(self,filling,**kwargs):
        spectrum.set_filling(self,filling=filling,**kwargs)

    def __init__(self,geometry=None):
        self.data = dict() # empty dictionary with various data
        self.has_spin = True # has spin degree of freedom
        self.V = None # density-density interaction
        self.Vchannels = None # the x/y/z exchange channels and the
        # density-density part of the interaction, kept separately because
        # self.V is a single matrix and an isotropic J and an anisotropic
        # Jz leave exactly the same one in it. Set by the exchange SCF
        # (scftk.spinspin), read by the spin-channel RPA
        # (chitk.spinchi._full_spin_U)
        self.has_kondo = False # has Kondo sites
        self.prefix = "" # a string used a prefix for different files
        self.path = "" # a path used for different files
        self.has_eh = False # has electron hole pairs
        self.get_eh_sector = None # no function for getting electrons
        self.fermi_energy = 0.0 # fermi energy at zero
        self.dimensionality = 0 # dimensionality of the Hamiltonian
        self.temperature = 0.0 # temperature of the Hamiltonian
        # the filling a normal-state mean-field loop (or set_filling) held,
        # and the mesh it held it on, from which the readouts rebuild the
        # occupations of the loop (temperaturetk.occupations); None for any
        # other Hamiltonian
        self.filling = None
        self.filling_nk = None
        # the filling the simplices count in the normal state of a loop with
        # integration="triangle" or "qtci", None for any other Hamiltonian:
        # the points of the mesh of the loop hold another one
        # (temperaturetk.occupations.loop_simplex, readout_nk)
        self.simplex_filling = None
        # what the mean-field loop that made this Hamiltonian held: True
        # for one filling (the loop searched its chemical potential),
        # False for a given chemical potential (fermi=), None for a
        # Hamiltonian from no loop and for a loop that holds something
        # else (a filling per site, the Kondo and the Anderson lattice).
        # The dressed responses of a state that held its filling hold the
        # number of electrons too, see chitk.channelchi.holds_number
        self.holds_filling = None
        # the sum of the chemical potentials that the mean-field loops which
        # made this Hamiltonian subtracted from its matrices, with -mu on the
        # electrons and +mu on the holes; zero for a Hamiltonian from no loop.
        # A restart of a loop undoes it, see scftk.mfconstrains.obj2mf
        self.loop_shift = 0.
        # how the mean-field loop that made this Hamiltonian summed its
        # density matrix over the Brillouin zone, its integration= ("ed",
        # the sum over the uniform k-mesh, "triangle", "qtci", "kpm",
        # "ultracell"); None for a Hamiltonian from no loop and for a loop
        # with its own responses (the Kondo and the Anderson lattice). The
        # dressed response of a superconductor conserves the charge only
        # after a loop that sums over every state of the uniform k-mesh,
        # see chitk.channelchi.require_grid_sum. Creating the Nambu spinor
        # clears the record of a loop of the normal state
        # (superconductivity.turn_nambu): that loop converged no pairing,
        # and one added afterwards is set by hand
        self.integration = None
        # what the state of that loop is, written when the loop ends
        # (scftk.superscf.record_loop_state): whether it ended with a
        # condensate, and whether its density matrix kept only the states
        # inside an energy cut (the ultracell with emax= or window=).
        # None for a Hamiltonian from no loop
        self.condensate = None
        self.energy_cut = None
        # the error of the matrix elements, in units of energy: a
        # mean-field loop writes scftk.superscf.loop_error. None for a
        # Hamiltonian built from its terms, exact up to rounding. Read through
        # htk.symmetry.energy_error by the checks of time reversal and of the
        # topological invariants; an average over a group does not use it
        self.matrix_error = None
        # the matrices at the end of the mean-field loop, by which the dressed
        # responses see that a term was added afterwards
        # (scftk.loopmatrices.require_loop_state); None without a loop
        self.loop_matrices = None
        self.is_sparse = False
        self.is_multicell = False # for hamiltonians with hoppings to several neighbors
        self.hopping_dict = {} # hopping dictonary
        self.has_hopping_dict = False # has hopping dictonary
        self.non_hermitian = False # non hermitian Hamiltonian
        self.os_gen = None # occupied states generator, for topology
        self.os_minima = None # function with the regions where they rotate fast
        if not geometry is None:
    # dimensionality of the system
          self.dimensionality = geometry.dimensionality 
          # a copy, so a change of the geometry given does not reach here
          self.geometry = geometry.copy()
          self.num_orbitals = len(geometry.x)
    def get_hk_gen(self,**kwargs):
        """ Generate kdependent hamiltonian"""
        #if self.is_multicell:
        out = multicell.hk_gen(self,**kwargs) # for multicell
       # else: out = hk_gen(self) # for normal cells
        return out

    def has_time_reversal_symmetry(self):
        """Check if a Hamiltonian has time reversal symmetry"""
        from .htk import symmetry
        return symmetry.has_time_reversal_symmetry(self)

    def get_qpi(self,**kwargs):
        from .chitk import qpi
        return qpi.get_qpi(self,**kwargs)
    def get_qpi_impurity(self,**kwargs):
        """Real-space-impurity QPI (supercell + real-space impurities +
        ARPACK LDOS + direct Fourier transform); see
        qpitk.realspace.get_qpi_impurity for the full docstring"""
        from .qpitk.realspace import get_qpi_impurity
        return get_qpi_impurity(self,**kwargs)
    def get_rkky(self,**kwargs):
        #from .chitk import magneticresponse
        from . import rkky
        return rkky.rkky(self,**kwargs)
    @get_docstring(ldos.get_ldos)
    def get_ldos(self,**kwargs):
        return ldos.get_ldos(self,**kwargs)
    def get_gk_gen(self,delta=None,operator=None,canonical_phase=False):
      """Return the Green function generator, with the broadening delta, by
      default 1e-3 times the largest hopping"""
      if delta is None:
          from .htk.green import gk_delta,scaled_energy
          delta = scaled_energy(self,gk_delta)
      hkgen = self.get_hk_gen() # Hamiltonian generator
      def f(k=[0.,0.,0.],e=0.0,inv=False):
          hk = hkgen(k) # get matrix
          if canonical_phase: # use a Bloch phase in all the sites
              from .topologytk.green import canonical_phases
              u = canonical_phases(self,k) # U = diag(u), see there
              if algebra.issparse(hk): # keep the storage
                  from scipy.sparse import diags
                  hk = diags(np.conj(u))@hk@diags(u)
              else: hk = np.conj(u)[:,None]*np.asarray(hk)*u[None,:]
          if operator is not None: 
              hk = algebra.dagger(operator)@hk@operator # project
          if not self.is_sparse: # dense Hamiltonians
              out = np.identity(hk.shape[0])*(e+1j*delta) - hk
              if not inv: 
                  out = algebra.inv(algebra.todense(out)) # Green's function
              else: out = out # just the Hamiltonian
          else: # for sparse, use the Operator object
              from scipy.sparse import identity
              g = identity(hk.shape[0])*(e+1j*delta) - hk
              out = operators.Operator(g) # get the inverse operator
              if not inv: out = out.inv() # Green's function
              else: out = out # just the Hamiltonian
          return out
      return f
    def to_canonical_gauge(self,m,k):
        """Return a matrix in the canonical gauge"""
        from . import gauge
        return gauge.to_canonical_gauge(self,m,k) # return the matrix
    def print_hamiltonian(self):
        """Print hamiltonian on screen"""
        print_hamiltonian(self)
    def check_mode(self,n):
        """Verify the type of Hamiltonian"""
        return hamiltonianmode.check_mode(self,n)
    def get_bandwidth(self,**kwargs):
        from .spectrum import get_bandwidth
        return get_bandwidth(self,**kwargs)
    def diagonalize(self,nkpoints=100):
      """Return eigenvalues"""
      (k,e) = self.get_bands(nk=nkpoints,write=False)
      return e
    def get_fermi4filling(self,filling,**kwargs):
        """Return the fermi energy for a certain filling"""
        return spectrum.get_fermi4filling(self,filling,**kwargs)
    def get_dos(self,**kwargs):
        from . import dos
        return dos.get_dos(self,**kwargs)
    def get_density(self,**kwargs):
        from .ldostk import atomicmultildos
        return atomicmultildos.get_density(self,**kwargs)
    def get_bands(self,**kwargs):
        """ Compute the bandstructure, optionally with operator
        expectation values (operator can be a single spec or a list)"""
        return bandstructure.get_bands(self,**kwargs)
    def get_bands_map(self,**kwargs):
        """ Returns a figure with the bandstructure"""
        return bandstructure.get_bands_map(self,**kwargs)
    def get_kdos_bands(self,**kwargs):
        from .kdos import kdos_bands
        return kdos_bands(self,**kwargs)
    def get_unfolded_kpath(self,*args,**kwargs):
        """k-path of the primitive cell, in this supercell's coordinates"""
        from .unfolding import get_unfolded_kpath
        return get_unfolded_kpath(self,*args,**kwargs)
    def get_surface_kdos(self,**kwargs):
        from .kdos import surface_kdos
        return surface_kdos(self,**kwargs)
    def add_sublattice_imbalance(self,mass):
      """ Adds a sublattice imbalance """
      require_sublattice(self,"add_sublattice_imbalance","staggers the "
        +"onsite energy between the two sublattices")
      if self.geometry.sublattice_number!=2:
          raise ValueError("add_sublattice_imbalance is defined for two "
            +"sublattices, and this geometry has "
            +str(self.geometry.sublattice_number)+", whose sublattice index "
            +"runs 0,1,2,... rather than +-1, so a single mass has no "
            +"staggering to apply. Use add_onsite with a per-site profile "
            +"instead, e.g. h.add_onsite(lambda r: ...).")
      add_sublattice_imbalance(self,mass)
    def add_antiferromagnetism(self,mass):
        """ Adds antiferromagnetic imbalanc """
        require_sublattice(self,"add_antiferromagnetism","staggers the "
          +"magnetization between sublattices")
        if self.geometry.sublattice_number==2:
            magnetism.add_antiferromagnetism(self,mass)
        elif self.geometry.sublattice_number>2:
            magnetism.add_frustrated_antiferromagnetism(self,mass)
        else: raise ValueError("a geometry with "
            +str(self.geometry.sublattice_number)+" sublattices has no "
            +"antiferromagnetic pattern to write")
    def turn_nambu(self):
        """Add electron hole degree of freedom"""
        self.get_eh_sector = get_eh_sector_odd_even # assign function
        superconductivity.turn_nambu(self)
    def add_swave(self,*args,**kwargs):
        """ Adds swave superconducting pairing"""
        superconductivity.add_swave_to_hamiltonian(self,*args,**kwargs)
    def setup_nambu_spinor(self): self.add_swave(0.0)
    def get_anomalous_hamiltonian(self):
        """Return a Hamiltonian only with the anomalous part"""
        return superconductivity.get_anomalous_hamiltonian(self)
    def add_pairing(self,**kwargs):
        """ Add a general pairing matrix, uu,dd,ud"""
        superconductivity.add_pairing_to_hamiltonian(self,**kwargs)
    def same_hamiltonian(self,*args,**kwargs):
        """Check if two hamiltonians are the same"""
        return hamiltonianmode.same_hamiltonian(self,*args,**kwargs)
    def get_supercell(self,nsuper,**kwargs):
      """The supercell of nsuper repetitions along the lattice vectors (a
      number, or one per direction), or along the rows of an integer
      matrix M, A_supercell = M A, for any M (htk.supercell.matrix_supercell).
      M is 3x3, or dxd on a d-dimensional lattice, padded with 1 along
      the missing directions. A non-integer factor in 2d, np.sqrt(7), is
      the cell of that many unit cells that the geometry method picks
      (htk.supercell.volume_supercell)"""
      # the contract is a new Hamiltonian, so the no-op cases return a copy
      # and never an alias of self, which the caller would then mutate
      if nsuper is None: return self.copy() # do nothing
      if self.dimensionality==0: return self.copy() # nothing to replicate
      if np.ndim(nsuper)==2: # a supercell matrix, A_S = M A
          from .htk.supercell import matrix_supercell
          return matrix_supercell(self,nsuper,**kwargs)
      try: 
          nsuper[0] # check if it is a tuple 
          ns = nsuper # array as input
      except: # a single number was given
          if nsuper==1: return self.copy() # nothing to replicate
          if self.dimensionality==1: ns = [nsuper,1,1]
          elif self.dimensionality==2: ns = [nsuper,nsuper,1]
          elif self.dimensionality==3: ns = [nsuper,nsuper,nsuper]
          else: raise
      # a sequence is padded to three components and checked against the
      # dimensionality here: multicell.supercell_hamiltonian unpacks three
      # of them, while the geometry only reads the first `dimensionality`
      ns = normalize_nsuper(self,ns)
      if np.max(np.abs(np.array(ns,dtype=float)-np.round(ns)))>1e-5:
          from .htk.supercell import volume_supercell # e.g. np.sqrt(7)
          return volume_supercell(self,ns,**kwargs)
      return multicell.supercell_hamiltonian(self,nsuper=ns,**kwargs)
    def supercell(self,*args,**kwargs):
      return self.get_supercell(*args,**kwargs)
    def get_ultracell(self,hs,emax=None,window=None,rebuild_basis=False,
            onsite=None,exchange=None):
      """The supercell hs of this unit cell, with any modulation added to
      it, solved in the Bloch states of this unit cell with energy up to
      emax, or in the window=(emin,emax) with the states below emin frozen
      (the ultra long-range method). With the size of the supercell in
      place of hs, the modulation is onsite= and exchange=, functions of
      position kept as their harmonics, and the supercell is never built;
      see ultracell.Ultracell"""
      from .ultracell import Ultracell
      return Ultracell(self,hs,emax=emax,window=window,
              rebuild_basis=rebuild_basis,onsite=onsite,exchange=exchange)
    def set_finite_system(self,**kwargs):
      """ Transforms the system into a finite system"""
      return set_finite_system(self,**kwargs) 
    def get_gap(self,**kwargs):
      """Returns the gap of the Hamiltonian"""
      from . import gap
      return gap.get_gap(self,**kwargs) # return the gap
    def save(self,output_file="hamiltonian.pkl"):
      """ Write the hamiltonian in a file"""
      inout.save(self,output_file) # write in a file
    write = save # just in case
    def read(self,output_file="hamiltonian.pkl"):
      """ Read the Hamiltonian"""
      return load(output_file) # read Hamiltonian

    def load(self,**kwargs): return self.read(**kwargs)

    @get_docstring(spectrum.total_energy)
    def get_total_energy(self,**kwargs):
      return spectrum.total_energy(self,**kwargs)

    def total_energy(self,**kwargs): return self.get_total_energy(**kwargs)

    def add_zeeman(self,zeeman):
        """Adds zeeman to the matrix """
        self.turn_spinful()
        from .magnetism import add_zeeman
        add_zeeman(self,zeeman=zeeman)
    def add_magnetism(self,m):
        """Adds magnetism, new version of zeeman"""
        self.turn_spinful()
        from .magnetism import add_magnetism
        add_magnetism(self,m)
    def add_exchange(self,m): self.add_magnetism(m)
    def turn_spinful(self,**kwargs):
        from .htk.mode import turn_spinful
        from .htk.supercell import drop_interaction
        was_spinful = self.has_spin
        turn_spinful(self,**kwargs)
        # a spinless interaction has no single spinful image: the onsite
        # V_ii n_i n_i of spinless fermions is a one-body term, while
        # spinful it would also couple n_up n_dn
        if not was_spinful: drop_interaction(self)
    def remove_spin(self,channel="up"):
      """Removes spin degree of freedom"""
      if self.check_mode("spinless"): return # do nothing
      elif self.check_mode("spinful"):
          if channel=="up": c = 0
          elif channel=="dn": c = 1
          else:
              raise ValueError("unknown spin channel; remove_spin accepts 'up' "
                      "and 'dn'")
          def f(m): return des_spin(m,component=c)
          self.modify_hamiltonian_matrices(f) # modify the matrices
          self.has_spin = False # set to spinless
          # one spin channel of an interaction is another interaction
          from .htk.supercell import drop_interaction
          drop_interaction(self)
      else:
          raise NotImplementedError("remove_spin is not implemented for "
                  "Hamiltonians with the electron-hole (Nambu) degree of "
                  "freedom; call h.remove_nambu() first")
    def remove_nambu(self):
      if self.check_mode("spinful_nambu"): 
          def f(m):
              return superconductivity.get_eh_sector(m,i=0,j=0)
          self.modify_hamiltonian_matrices(f) # modify the matrices
          from .bsetk.interaction import laboratory_interaction
          self.V = laboratory_interaction(self) # the record of a normal loop
          self.has_eh = False # set to normal
          # a Nambu loop with integration="triangle" or "qtci" sums the
          # points of the mesh and not the simplices (dmtk.simplexdm), so
          # the normal state it leaves is summed over the points too, as
          # remove_pairing gives it
          if self.integration in ("triangle","qtci"): self.integration = "ed"
      elif self.check_mode("spinful"): pass
      elif self.check_mode("spinless"): pass
      else:
          raise NotImplementedError("remove_nambu is not implemented for this "
                  "Hilbert space")
    def add_onsite(self,fermi):
      """Add an onsite energy: a number, one value per site, or a function
      of the position. A complex one is a gain or a loss, for a Hamiltonian
      built with non_hermitian=True"""
      shift_fermi(self,fermi)
    def get_topological_invariant(self,**kwargs):
        """Return a topological invariant of the occupied bands.

        In one dimension this is the Z2 invariant for a time-reversal-
        symmetric superconductor (class DIII) and the Berry (Zak) phase
        otherwise. In two it is the Z2 invariant for a spinful Hamiltonian
        with time-reversal symmetry and the Chern number otherwise, and in
        three the strong and weak Z2 indices (nu0,(nu1,nu2,nu3)) for a
        spinful Hamiltonian with time-reversal symmetry and the Chern
        vector (C1,C2,C3) otherwise. The Z2 counts Kramers pairs, so a
        spinless Hamiltonian has none. A 0d Hamiltonian raises.

        The keywords are those of the routine that computes it, in
        topology.py: z2_invariant_1d or berry_phase, z2_invariant (nk, nt,
        nocc) or chern (nk), z2_invariant_3d or chern_vector (nk, nt)"""
        if self.dimensionality==0:
            raise ValueError("a 0-dimensional (finite) Hamiltonian has no "
              +"Brillouin zone, so no topological invariant is defined for "
              +"it; build a periodic system, or look at the spectrum of "
              +"the finite cluster instead")
        elif self.dimensionality==1:
            if self.has_eh and self.has_time_reversal_symmetry():
                return topology.z2_invariant_1d(self,**kwargs) # class DIII
            return topology.berry_phase(self,**kwargs) # Zak phase
        elif self.dimensionality==2: 
            if self.has_spin and self.has_time_reversal_symmetry():
                return topology.z2_invariant(self,**kwargs)
            else:
                return topology.chern(self,**kwargs)
        elif self.dimensionality==3:
            if self.has_spin and self.has_time_reversal_symmetry():
                return topology.z2_invariant_3d(self,**kwargs)
            else:
                return topology.chern_vector(self,**kwargs)
        else:
            raise ValueError("no topological invariant is defined for a "
              +"Hamiltonian of dimensionality "+str(self.dimensionality))
    def shift_fermi(self,fermi): self.add_onsite(fermi)  
    def first_neighbors(self):
      """ Create first neighbor hopping"""
      if 0<=self.dimensionality<3:
        first_neighborsnd(self)
      elif self.dimensionality == 3:
        from .multicell import first_neighbors as fnm
        fnm(self)
      else:
          raise ValueError("the first-neighbor hopping needs a dimensionality "
                  "between 0 and 3")
    def add_hopping_matrix(self,fm,**kwargs):
        """
        Add a certain hopping matrix to the Hamiltonian. Any extra keyword
        is forwarded to the geometry's Hamiltonian builder: fm is evaluated
        on every cell with a pair of sites within rcut=5.0, so pass a
        larger rcut (or a box of cells, nc) when fm reaches farther.

        fm is read on one cell R of each pair R, -R, and the hopping to -R
        is fm in the opposite direction of the same bonds, so fm does not
        have to have the period of the lattice. A non-reciprocal fm needs a
        Hamiltonian built with non_hermitian=True, or non_hermitian=True
        here
        """
        if not self.is_multicell: 
            self.turn_multicell()
            #raise # this may not work for multicell
        # the term in the sparsity of this Hamiltonian, unless asked: the
        # builder's own default mixed dense blocks into a sparse one
        kwargs.setdefault("is_sparse",self.is_sparse)
        non_hermitian = kwargs.pop("non_hermitian",self.non_hermitian)
        from .htk.g2h import is_forward
        from .multihopping import MultiHopping
        def build(f): # f on the cell 0 and the forward cells
            return self.geometry.get_hamiltonian(has_spin=self.has_spin,
                is_multicell=self.is_multicell,mgenerator=f,**kwargs)
        h = build(fm) # generate a new Hamiltonian
        # the opposite direction of each bond; build stores fr in the
        # forward cells, and its adjoint, fm itself, in the others
        def fr(r1,r2): return algebra.dagger(fm(np.array(r2),np.array(r1)))
        def forward(d): return d==(0,0,0) or is_forward(d)
        term = {d:m for (d,m) in h.get_dict().items() if forward(d)}
        term.update({d:m for (d,m) in build(fr).get_dict().items()
                     if not forward(d)})
        # fm is a hopping of the electrons, its hole part follows
        if self.has_eh: term = {d:self.spinful2full(m)
                                for (d,m) in term.items()}
        h.non_hermitian = non_hermitian # before the check of the hoppings
        h.set_multihopping(MultiHopping(term))
        self.add_hamiltonian(h) # add this contribution
    def add_hamiltonian(self,h):
        """
        Add the hoppings of another Hamiltonian. The result is
        non-Hermitian when one of the two is
        """
        if not self.is_multicell: # not implemented
            self.turn_multicell()
        # this used to loop over the directions self already had, so any
        # lattice direction present only in h was dropped in silence
        from .multihopping import MultiHopping
        self.non_hermitian = self.non_hermitian or h.non_hermitian
        from .peierls import phases_of_a_sum
        self.orbital_phases = phases_of_a_sum(self,h)
        self.has_orbital_field = self.has_orbital_field or h.has_orbital_field
        term = h.get_dict()
        require_hermitian_term(self,term,"the added hopping")
        mh = MultiHopping(self.get_dict()) + MultiHopping(term)
        self.set_multihopping(mh) # store the merged hoppings
    def get_dict(self):
        """
        Return the dictionary that yields the hoppings
        """
        if not self.is_multicell: # not implemented
            self = self.get_multicell()
        hop = dict()
        hop[(0,0,0)] = self.intra
        for t in self.hopping: 
            hop[tuple(np.array(t.dir))] = t.m
        return hop # return dictionary
    @get_docstring(ldos.multi_ldos)
    def get_multildos(self,**kwargs):
        return ldos.multi_ldos(self,**kwargs)
    def get_multihopping(self):
        """Return a multihopping object"""
        from .multihopping import MultiHopping
        return MultiHopping(self.get_dict())
    @get_docstring(VJinteraction)
    def get_mean_field_hamiltonian(self,return_total_energy=False,
            integration="ed",**kwargs):
        from . import keywords
        from .scftk import densitydensity, spinspin
        integration = keywords.canonical(integration, # in any case
                densitydensity.get_integration_names()
                +list(spinspin._INTEGRATIONS))
        if self.has_spin and integration in ("ed","kpm","ultracell"):
            scf = VJinteraction(self,integration=integration,**kwargs)
        else:
            # VJinteraction requires has_spin (spin-spin exchange has no
            # meaning for a spinless Hamiltonian -- see its own has_spin
            # check) and only supports integration="ed"/"kpm"/"ultracell"
            # (no qtci/solver zoo); fall back for the remaining
            # combinations (a spinless ultracell among them) to
            # whichever of Vinteraction/Vinteraction_kpm supports this
            # integration mode -- Vinteraction itself never learned "kpm"
            # (that is Vinteraction_kpm's own separate entry point), so
            # route there explicitly instead of forwarding integration="kpm"
            # into Vinteraction's get_dm, which accepts the names of
            # scftk.densitydensity.get_integration_names() ("ed", "qtci",
            # "triangle")
            if kwargs.pop("collinear",False): # only VJinteraction has it
                from . import check
                check.require_spin(self,"collinear=True")
                raise NotImplementedError("collinear=True is only built "
                        "for integration=\"ed\", which diagonalizes H(k); "
                        "integration=%r takes its density matrix another "
                        "way. Drop collinear=True" % (integration,))
            if checkclass.is_iterable(kwargs.get("filling")) and not self.has_spin:
                from . import check # a per-site filling needs VJinteraction
                check.require_spin(self,"a per-site (array) filling "
                        "(supported only by VJinteraction)")
            if integration=="kpm":
                scf = Vinteraction_kpm(self,**kwargs)
            else:
                scf = Vinteraction(self,integration=integration,**kwargs)
        return _mean_field_scf_result(scf,return_total_energy)
    @get_docstring(Vinteraction_kpm)
    def get_mean_field_hamiltonian_kpm(self,return_total_energy=False,**kwargs):
        """KPM-based (sparse, Chebyshev) alternative to
        get_mean_field_hamiltonian: instead of diagonalizing the Bloch
        Hamiltonian H(k) at each k-point, evaluates only the density-matrix
        elements required by the provided interaction (U, V1, V2, V3, Vr)
        through Chebyshev recursion on H(k). Meant for large/sparse
        Hamiltonians; see scftk.densitydensity_kpm."""
        return _mean_field_scf_result(Vinteraction_kpm(self,**kwargs),return_total_energy)
    @get_docstring(SzSz)
    def get_szsz_mean_field_hamiltonian(self,return_total_energy=False,**kwargs):
        return _mean_field_scf_result(SzSz(self,**kwargs),return_total_energy)
    @get_docstring(SxSx)
    def get_sxsx_mean_field_hamiltonian(self,return_total_energy=False,**kwargs):
        return _mean_field_scf_result(SxSx(self,**kwargs),return_total_energy)
    @get_docstring(SySy)
    def get_sysy_mean_field_hamiltonian(self,return_total_energy=False,**kwargs):
        return _mean_field_scf_result(SySy(self,**kwargs),return_total_energy)
    @get_docstring(Jinteraction)
    def get_exchange_mean_field_hamiltonian(self,return_total_energy=False,**kwargs):
        return _mean_field_scf_result(Jinteraction(self,**kwargs),return_total_energy)
    @get_docstring(VJinteraction)
    def get_combined_mean_field_hamiltonian(self,return_total_energy=False,**kwargs):
        return _mean_field_scf_result(VJinteraction(self,**kwargs),return_total_energy)
    def get_tails(self,discard=None):
        """Return the energies and the inverse localization length of every
        state of a finite chain, in units of the inverse site spacing, from a
        fit of the exponential decay of its density on the sites, which needs
        at least 4 of them. It is infinite for a state whose density away from
        its maximum is below 1e-10.

        discard(w) leaves out the states for which it is true, from the
        amplitude w of the state on each site"""
        if self.dimensionality!=0:
            raise ValueError("the tails of the wavefunctions are only defined "
                    "for 0d Hamiltonians")
        require_hermitian(self,"the localization length of the states")
        return tails.hamiltonian_tails(self,discard=discard)
    def copy(self):
        """
        Return a copy of the hamiltonian
        """
        from copy import deepcopy
        return deepcopy(self)
    def is_zero(self): return self.get_multihopping().is_zero()
    def check(self,**kwargs):
        """
        Check if the Hamiltonian is OK
        """
        from . import check
        check.check_hamiltonian(self,**kwargs) # check the Hamiltonian
    def enforce_eh(self):
        """Enforce electron-hole symmetry in the Hamiltonian"""
        # the routine is not written yet, so say so and change nothing: the
        # two lines that used to run first were a Python-2 absolute import
        # (which raised ModuleNotFoundError before this guard could fire)
        # and a turn_multicell() that mutated the Hamiltonian on the way out
        raise NotImplementedError("enforce_eh is not implemented")
    def turn_sparse(self):
        """
        Transforms the hamiltonian into a sparse hamiltonian
        """
        from scipy.sparse import csc_matrix
        def f(m):
            return csc_matrix(m)
        self.modify_hamiltonian_matrices(f) # modify the matrices
        self.is_sparse = True # sparse flag to true
    def turn_dense(self):
        """ Transforms the hamiltonian into a sparse hamiltonian"""
        def f(m):
            return algebra.todense(m)
        self.modify_hamiltonian_matrices(f) # modify the matrices
        self.is_sparse = False # sparse flag to true
    def get_dense(self):
        from .htk.modify import get_dense
        return get_dense(self)
    def add_rashba(self,c):
        """Adds Rashba coupling"""
        self._require_no_orbital_field("the Rashba coupling",c)
        from . import rashba
        rashba.add_rashba(self,c)
    def add_soc(self,t,**kwargs):
        self.add_kane_mele(t,**kwargs)
    def add_kane_mele(self,t,**kwargs):
        """ Adds a Kane-Mele SOC term"""  
        self._require_no_orbital_field("the Kane-Mele coupling",t)
        kanemele.add_kane_mele(self,t,**kwargs) # return kane-mele SOC
    def add_haldane(self,t):
        """ Adds a Haldane term"""  
        self._require_no_orbital_field("the Haldane coupling",t)
        kanemele.add_haldane(self,t) # return Haldane SOC
    def add_kekule(self,t):
        """
        Add Kekule coupling
        """
        self._require_no_orbital_field("the Kekule coupling",t)
        require_every_bond(self.geometry,"the Kekule coupling")
        if self.dimensionality==0: # zero dimensional
          m = kekule.kekule_matrix(self.geometry.r,t=t,sparse=self.is_sparse)
          require_hermitian_term(self,m,"the Kekule coupling")
          self.intra = self.intra + self.spinless2full(m)
        else: # workaround for higher dimensionality
          centers = kekule.periodic_kekule_positions(self.geometry)
          fm = kekule.kekule_function(self.geometry.r,t=t,centers=centers)
          self.add_hopping_matrix(fm) # add the Kekule hopping
    def add_chiral_kekule(self,**kwargs):
        """
        Add a chiral kekule hopping
        """
        self._require_no_orbital_field("the chiral Kekule coupling",
                *[kwargs.get(k,0.) for k in ("t1","t2")])
        require_every_bond(self.geometry,"the chiral Kekule coupling")
        fun = kekule.chiral_kekule(self.geometry,**kwargs)
        # fun already does its own complete bond classification (and,
        # if a non-default registry= was passed, its own registry
        # membership check), so go through bond_function_to_matrix
        # directly rather than add_kekule/kekule_function, which would
        # independently re-derive and re-apply *their own* (always
        # default-registry) mask on top -- silently zeroing out every
        # bond outside the default registry regardless of what fun
        # itself was built against.
        fm = kekule.bond_function_to_matrix(fun)
        if self.dimensionality==0: # zero dimensional
            m = fm(self.geometry.r,self.geometry.r)
            require_hermitian_term(self,m,"the Kekule coupling")
            self.intra = self.intra + self.spinless2full(m)
        else: # workaround for higher dimensionality
            self.add_hopping_matrix(fm) # add the Kekule hopping
  
    def add_modified_haldane(self,t):
        """
        Adds a Haldane term
        """  
        self._require_no_orbital_field("the anti-Haldane coupling",t)
        kanemele.add_modified_haldane(self,t) # return Haldane SOC
    def add_anti_kane_mele(self,t):
        """
        Adds an anti Kane-Mele term
        """  
        self._require_no_orbital_field("the anti Kane-Mele coupling",t)
        kanemele.add_anti_kane_mele(self,t) # return anti kane mele SOC
    def add_antihaldane(self,t):
        """Add an anti-Haldane term"""
        self.add_modified_haldane(t) # second name
    def add_valley_exchange(self,v):
        """Add a valley-space exchange term v=(vx,vy,vz).(tau_x,tau_y,tau_z),
        the valley-pseudospin analogue of add_exchange for real spin"""
        self._require_no_orbital_field("the valley exchange",v)
        from .operatortk.inplane_valley import add_valley_exchange
        add_valley_exchange(self,v)
    def add_crystal_field(self,v,**kwargs):
        """Add a crystal field term to the Hamiltonian"""
        from . import crystalfield
        crystalfield.hartree(self,v=v,**kwargs) 
    def add_peierls(self,mag_field,**kwargs):
        """
        Add an out-of-plane magnetic field, in flux quanta per unit area.
        A field whose gauge is not periodic on the lattice of the
        Hamiltonian raises ValueError; h.add_periodic_peierls(nphi) puts
        any integer number of flux quanta through a periodic 2d cell.
        mag_field can also be a callable r -> B(r), a non-uniform field
        for which a gauge is built (peierls.add_nonuniform_peierls, with
        the grid spacing dr=); on a ribbon or a 2d cell it must be periodic,
        and on a 2d cell its flux through the cell an integer
        """
        from .peierls import add_peierls
        add_peierls(self,mag_field=mag_field,**kwargs)
    def add_periodic_peierls(self,nphi):
        """Add an out-of-plane field of nphi flux quanta through the unit
        cell, in a gauge periodic for any integer nphi, see peierls.py"""
        from .peierls import add_periodic_peierls
        add_periodic_peierls(self,nphi)
    def add_orbital_magnetic_field(self,*args,**kwargs):
        self.add_peierls(*args,**kwargs)
    def add_inplane_bfield(self,**kwargs):
        """Add an in-plane magnetic field of strength b, in flux quanta
        per unit area as in add_peierls, at the in-plane angle phi (in
        units of pi). With the sign convention of add_peierls (the field is
        -curl A) the field vector is -b (cos(phi pi), sin(phi pi), 0), and
        a bond at the height z picks up the Peierls phase 2 pi b z per unit
        of its length normal to the field (peierls.add_bfield)"""
        from .peierls import add_inplane_bfield
        add_inplane_bfield(self,**kwargs)
    def align_magnetism(self,vectors=None):
        """Rotate the spin of every site so that its magnetic moment, or
        the direction given in vectors, one per site, lies along z"""
        from .rotate_spin import align_magnetism as align
        rotate_spin.require_no_local_rotation_channels(self,"align_magnetism")
        f = lambda m: align(m,vectors) # align the matrix
        if vectors is None: # get the magnetization
            mx = self.get_vev("mx")
            my = self.get_vev("my")
            mz = self.get_vev("mz")
            vectors = np.array([mx,my,mz]).T
        # with Nambu, the hole pair of a site (c_dn^dag,-c_up^dag) rotates as
        # its electron pair, and the pairing with both of them
        if self.has_eh: vectors = np.repeat(vectors,2,axis=0)
        self.modify_hamiltonian_matrices(f) # modify the matrices
        if self.is_sparse: self.turn_sparse() # align returns dense matrices
    def global_spin_rotation(self,**kwargs):
        """Rotate the spin of every site about the axis vector by angle, in
        units of pi, see rotate_spin.hamiltonian_spin_rotation"""
        return rotate_spin.hamiltonian_spin_rotation(self,**kwargs)
    def generate_spin_spiral(self,**kwargs):
        """Turn the spin frame along the wavevector qspiral, in reduced
        coordinates, see rotate_spin.generate_spin_spiral"""
        return rotate_spin.generate_spin_spiral(self,**kwargs)
    def get_magnetization(self,mode="vev",**kwargs):
        """Return the site-resolved magnetization, as an (nsites,3) array.

        Two different quantities go by this name:

        - mode="vev" (the default) returns the physical magnetization: the
          per-site expectation value of the Pauli matrices,
          (<sigma_x>,<sigma_y>,<sigma_z>), over the occupied states, i.e.
          get_vev("sx"/"sy"/"sz") with sz = diag(1,-1). The z component is
          n_up - n_dn, so a fully polarized electron gives 1, twice its
          <S_z> = 1/2. This is the moment, and it is what to report as one
          (halve it for the spin S = sigma/2). Being a Brillouin-zone
          integral it needs a k-mesh: pass nk, or rely on the mesh a
          self-consistent Hamiltonian remembers from its own loop. The
          same goes for the temperature: a self-consistent Hamiltonian is
          read at the T it was converged at (h.temperature, see
          densitymatrix.default_smearing), so that states degenerate with
          its Fermi level share their electrons as they did in the loop;
          pass T to override it. With the electron-hole (Nambu) degree of freedom the hole-hole block
          of the spin operators is dropped (operators.vev_operator), so
          that a BdG description of a state gives the same moment as the
          normal-state description of that same state.

        - mode="field" reads the magnetic *term written in the
          Hamiltonian* instead, i.e. the coefficients of sigma_x/y/z on
          each site, via extract("mx"/"my"/"mz"). After a self-consistent
          calculation that term is the mean-field exchange field: the
          natural order parameter of the loop, proportional -- not equal
          -- to the moment. On a Hamiltonian whose field was put in by
          hand with add_zeeman/add_exchange it hands that field straight
          back, rather than the polarization the field induces. That used
          to be the default, which made it easy to report a field as if it
          were a moment.

        Any extra keyword is forwarded to get_vev (e.g. nk) in "vev" mode.
        """
        if mode=="field":
            mx = self.extract(name="mx")
            my = self.extract(name="my")
            mz = self.extract(name="mz")
        elif mode=="vev":
            # the moment is a Brillouin-zone integral, so unlike the field
            # readout it has a k-mesh and needs a fine enough one: a
            # weakly polarized metal whose moment is 0.02 comes out as
            # exactly 0 on a mesh of 30 points. A Hamiltonian
            # produced by a self-consistent calculation is read on the mesh
            # it was converged on (temperaturetk.occupations.readout_nk)
            # one Brillouin-zone sweep for the three components, rather
            # than one per component: spectrum.ev takes a list of
            # operators and shares the diagonalization between them
            ops = []
            for name in ["sx","sy","sz"]:
                op = self.get_operator(name) # spin operator
                # counted once on a Nambu Hamiltonian, as in get_vev
                op = operators.vev_operator(self,op)
                ops.append(op.get_matrix())
            mx,my,mz = spectrum.site_ev(self,operator=ops,**kwargs)
        else:
            raise ValueError("unknown magnetization mode '"+str(mode)
              +"', expected 'field' (the magnetic term in the Hamiltonian) "
              +"or 'vev' (the expectation value of the spin operator)")
        return np.array([mx,my,mz]).T # return array
    def get_vev(self,operator=None,**kwargs):
        """
        Compute a VEV of a spatially resolved operator.

        With the electron-hole (Nambu) degree of freedom the sum runs over
        the whole particle-hole-redundant set of negative-energy BdG
        states, so a physical one-body observable is counted twice: the
        site occupation of a BdG Hamiltonian came out as 2 where the
        identical normal-state Hamiltonian gives 1, and its moment twice
        as large. The hole-hole block of the operator is therefore dropped
        there (operators.vev_operator), so that a BdG description of a
        state returns the same numbers as the normal-state description of
        that state, while a pairing operator, which lives in the
        electron-hole blocks, keeps its value: get_vev("spair") is the
        share of get_single_vev("spair") on each site. The electron-sector
        restriction this used to apply made every pairing operator zero.

        A Hermitian operator gives a real array. One that is not, like
        "spair", gives a complex one: the pairing amplitude has the phase of
        the condensate, and its modulus does not depend on the gauge.
        """
        op = self.get_operator(operator) # get an operator
        op = operators.vev_operator(self,op) # counted once, see above
        if op is not None and op.matrix is None:
            # an operator defined only by its action, and possibly a
            # different one at every kpoint: the Brillouin-zone sum has to
            # be done with the operator inside it, which spectrum.ev cannot
            # do because it contracts against an already k-summed density
            # matrix (see vev.kresolved_orbital_vev)
            from .vev import kresolved_orbital_vev
            return self.full2profile(kresolved_orbital_vev(self,op,**kwargs))
        if op is not None: op = op.get_matrix()
        return spectrum.site_ev(self,operator=op,**kwargs)[0]
    # for backwards compatibility
    def compute_vev(self,operator=None,**kwargs):
        return self.get_vev(operator=operator,**kwargs)
    def get_1dh(self,k=0.0):
        """Return the 1d Hamiltonian along the last lattice vector at a
        fixed transverse momentum, in reduced coordinates. Of a 2d
        Hamiltonian it is the chain along a2 at the momentum k along a1, a
        number or a one-element list, and of a 3d one the chain along a3 at
        k=(k1,k2) along a1 and a2. Its geometry has that lattice vector as
        the a1 of the chain. The hoppings can have any range. A chain with
        hoppings beyond the neighboring cell, or with a hopping that is not
        the dagger of the backward one, is multicell, so h1.inter is None.
        The interaction of a mean field is not kept: it couples the
        electrons of different transverse momenta, so the chain at one of
        them has no interaction of its own"""
        if self.dimensionality not in (2,3):
            raise NotImplementedError("get_1dh takes a 2d or a 3d "
                    "Hamiltonian, and returns the 1d one at a fixed "
                    "transverse momentum")
        # the momentum as a 3-vector, zero along the chain
        k = np.array(k,dtype=float).reshape(-1)
        if self.dimensionality==3:
            if len(k)<2 and np.any(k!=0.):
                raise ValueError("the transverse momentum of a 3d "
                        "Hamiltonian has two components, k=(k1,k2), got k="
                        +str(k.tolist()))
        k = np.concatenate([k,np.zeros(max(3-len(k),0))])
        from .htk.kchain import chain_hoppings,neighbor_hopping
        ts = chain_hoppings(self,k=k) # {cell along the chain: matrix}
        inter = neighbor_hopping(ts) # None if the chain needs all of them
        hout = self.copy() # copy the Hamiltonian
        if inter is None: # keep every hopping, forward and backward
            hout = multicell.set_dictionary(hout,
                             {(n,0,0):t for (n,t) in ts.items()})
            hout.inter = None
        else:
            hout.intra = ts[0] # store
            hout.inter = inter # store
            hout.is_multicell = False # as in 2d, a 3d one is multicell
            hout.hopping = []
        hout.dimensionality = 1 # one dimensional
        from .htk.supercell import drop_interaction
        drop_interaction(hout)
        # the mesh of the loop along the chain; the charge it held is the one
        # of every transverse momentum together, not of this one
        if getattr(self,"nk",None) is not None:
            from .kpointstk.kmesh import nk_per_direction
            hout.nk = nk_per_direction(self.nk,self.dimensionality)[-1]
        hout.filling = hout.filling_nk = None
        from . import sculpt
        g = hout.geometry
        # the chain runs along the last lattice vector
        if g.dimensionality==2: g.a1,g.a2 = g.a2,-g.a1
        else: g.a1,g.a2,g.a3 = g.a3,g.a1,g.a2
        g.dimensionality = 1 # one dimensional
        g.celldis = np.sqrt(g.a1.dot(g.a1)) # length of the cell
        # the cell is no longer a supercell of the primal one
        g.primal_geometry = None
        sculpt.drop_supercell_record(g)
        g.get_fractional() # and the reciprocal vectors
        return hout
    def get_multicell(self):
        """Return a multicell copy of the Hamiltonian, a new object even
        when this one is already multicell, so the result can be modified
        without touching this one. Internal read-only callers that do not
        want the copy use multicell.turn_multicell directly."""
        h = multicell.turn_multicell(self)
        if h is self: h = self.copy()
        return h
    def turn_multicell(self):
        """Conver to multicell Hamiltonian"""
        if self.is_multicell: return
        h = multicell.turn_multicell(self)
        self.is_multicell = True
        self.hopping = h.hopping # assign hopping
        # drop the attributes the hopping list supersedes, as the copy of
        # multicell.turn_multicell does: kept, h.inter went stale at the
        # first change of the hoppings, and a routine that read it (the
        # 1d decimation of dos_surface) used the old hopping in silence
        if self.dimensionality == 1: self.inter = None
        elif self.dimensionality == 2:
            for name in ("tx","ty","txy","txmy"):
                if hasattr(self,name): delattr(self,name)
    def get_no_multicell(self):
        """Return a multicell Hamiltonian"""
        h1 = multicell.turn_no_multicell(self)
        if not self.is_multicell or self.dimensionality>2: return h1 # as is
        # the hoppings h1 stands for against those of self, without
        # building the multicell form of h1: on a dense supercell of
        # dimension 2560 that round trip took 0.9 s, in copies
        diff = multicell.no_multicell_mismatch(self,h1)
        if diff>1e-6:
            raise ValueError("this Hamiltonian cannot be written in the "
                    "non-multicell form: it couples cells beyond first "
                    "neighbors, or a hopping is not the dagger of the one "
                    "in the opposite direction (difference %.2e)"%diff)
        else: return h1 # return the Hamiltonian
    def clean(self):
        """Clean a Hamiltonian"""
        from .clean import clean_hamiltonian
        clean_hamiltonian(self)
    def get_operator(self,name,**kwargs):
        """Return a certain operator"""
        from .operatortk import registry
        return operators.object2operator(registry.get_operator(self,name,
            **kwargs))
    def extract(self,name,**kwargs): 
        """Extract something from the Hamiltonian"""
        return extract.extract_from_hamiltonian(self,name,**kwargs)
    @get_docstring(dvector.dvector_non_unitarity_map)
    def write_non_unitarity(self,**kwargs):
        dvector.dvector_non_unitarity_map(self,**kwargs)
    def write_magnetization(self,**kwargs):
        from .htk.write import write_magnetization
        write_magnetization(self,**kwargs)
    def write_onsite(self,zero_average=False,**kwargs):
        """Extract onsite energy"""
        d = self.extract("density")
        if zero_average: d = d - np.mean(d)
        self.geometry.write_profile(d,name="ONSITE.OUT",**kwargs)
    def write_hopping(self,**kwargs):
        groundstate.hopping(self,**kwargs)
    def write_anomalous_hopping(self,**kwargs):
        groundstate.anomalous_hopping(self,**kwargs)
    def write_swave(self,**kwargs):
        """Write the swave pairing"""
        groundstate.swave(self,**kwargs)
    def get_ipr(self,**kwargs):
        """Return the energies and the inverse participation ratio of every
        eigenstate, the sum over the sites of the square of its density. For a
        periodic Hamiltonian, of every state of the k-mesh with nk points per
        direction"""
        from . import ipr
        require_hermitian(self,"the IPR")
        return ipr.ipr(self,**kwargs)
    @get_docstring(dvector.dvector_non_unitarity)
    def get_dvector_non_unitarity(self,**kwargs):
        return dvector.dvector_non_unitarity(self,**kwargs)
    def get_density_matrix(self,**kwargs):
        """Return the density matrix.

        Note the index convention: this is
        dm[i,j] = sum_occ conj(psi_i) psi_j, the transpose of the usual
        one, so an expectation value is Tr(dm.T@A) and NOT Tr(dm@A) --
        the two differ by a sign for any purely imaginary operator (sy,
        valley, current). See densitymatrix.full_dm for why the convention
        is what it is. h.get_vev(operator) does this correctly and is the
        way to get an expectation value.
        """
        from . import densitymatrix
        return densitymatrix.full_dm(self,**kwargs)
    @get_docstring(superconductivity.average_hamiltonian_dvector)
    def get_average_dvector(self,**kwargs):
        return superconductivity.average_hamiltonian_dvector(self,**kwargs)
    def didv(self,**kwargs):
        from .transporttk.localprobe import Hamiltonian_didv
        return Hamiltonian_didv(self,**kwargs)
    def didv_curve(self,energies,**kwargs):
        from .transporttk.localprobe import Hamiltonian_didv_curve
        return Hamiltonian_didv_curve(self,energies,**kwargs)
    def get_central_heterostructure(self,i=0,j=None,left=None,right=None,**kwargs):
        """Two-terminal transport with `self` as the central scattering
        region, contacted by two semi-infinite 1D chain leads at sites
        `i`/`j` (see transporttk.central for details, including how to
        use a superconducting lead). Returns a Heterostructure."""
        from .transporttk.central import get_central_heterostructure
        return get_central_heterostructure(self,i=i,j=j,left=left,
                                            right=right,**kwargs)
    def get_dm_vev(self,A,**kwargs):
        # this used to be `from . import get_dm_vev`, a package attribute
        # that src/pyqula/__init__.py deliberately never populates, so the
        # method raised ImportError for every argument
        from .vev import get_dm_vev
        return get_dm_vev(self,A,**kwargs)
    def get_single_vev(self,A,**kwargs):
        # a single number, as the user guide documents it: spectrum.ev
        # returns one entry per operator and there is one operator here,
        # so this used to hand back an array of length one
        A = self.get_operator(A) # get an operator
        A = operators.vev_operator(self,A) # counted once, see get_vev
        if A.matrix is None: # applied inside the sum over kpoints, see get_vev
            from .vev import kresolved_orbital_vev
            return np.sum(kresolved_orbital_vev(self,A,**kwargs)).item()
        m = A.get_matrix()
        return operators.vev_values(m,spectrum.ev(self,operator=m,
                **kwargs))[0].item()
    def get_several_vev(self,As,**kwargs):
        As = [self.get_operator(A) for A in As] # get an operator
        if all(A.matrix is not None for A in As): # all of them are matrices
            # contract them against one density matrix, built once, each
            # counted once on a Nambu Hamiltonian, see get_vev
            As = [operators.vev_operator(self,A) for A in As]
            ms = [A.get_matrix() for A in As]
            vs = spectrum.ev(self,operator=ms,**kwargs)
            return np.array([operators.vev_values(m,v)
                    for (m,v) in zip(ms,vs)])
        # get_single_vev drops the hole-hole block itself
        return np.array([self.get_single_vev(A,**kwargs) for A in As])


hamiltonian = Hamiltonian





def normalize_nsuper(h,nsuper):
  """Turn the number of repetitions of a supercell into a (n1,n2,n3) triple

  Only a single number used to be padded, so a two-component sequence --
  which Geometry.get_supercell accepts -- raised a bare IndexError inside
  the supercell builder, and a three-component one on a 2d Hamiltonian
  built matrices of n1*n2*n3 cells next to a geometry of n1*n2, with
  nothing downstream noticing."""
  ns = [n for n in nsuper] # as a list
  if len(ns)>3:
      raise ValueError("nsuper has "+str(len(ns))+" components, but a "
              "supercell has at most three (one per lattice vector)")
  ns = ns + [1 for i in range(3-len(ns))] # pad the missing directions
  for i in range(h.dimensionality,3): # directions the lattice does not have
      if ns[i]!=1:
          raise ValueError("nsuper asks for "+str(ns[i])+" repetitions along "
                  "direction "+str(i)+", but this Hamiltonian is "
                  +str(h.dimensionality)+"-dimensional; only its first "
                  +str(h.dimensionality)+" components may differ from 1")
  # a whole number given as a float, 7.0 or np.sqrt(49), is that integer;
  # a non-integer factor, np.sqrt(7), is kept for the volume supercell
  from .supercell import is_whole
  return [int(round(n)) if is_whole(n) else n for n in ns]


def print_hamiltonian(h):
  """ Print the hamilotnian on screen """
  from scipy.sparse import coo_matrix as coo # import sparse matrix
  # the real-space hoppings, which every Hamiltonian has: this used to read
  # h.inter, an attribute only a non-multicell 1d Hamiltonian carries, so it
  # raised AttributeError on every 2d and 3d lattice
  dd = h.get_multihopping().get_dict() # dictionary of hoppings
  # the intracell block first, then the neighboring cells, in a stable order
  keys = sorted(dd,key=lambda d: (np.max(np.abs(d)),tuple(d)))
  for key in keys: # loop over directions
    if np.max(np.abs(key))==0: print("Intracell matrix")
    else: print("Hopping matrix to the cell",tuple([int(i) for i in key]))
    print(coo(dd[key]))
  return


from .htk.cdw import add_sublattice_imbalance


def require_sublattice(h,name,what):
    """Refuse a sublattice-staggered term on a geometry with no sublattice.

    These used to be silent no-ops, so a caller building "a gapped
    semiconductor" on a triangular lattice got a gapless metal and no
    warning."""
    if not h.geometry.has_sublattice:
        raise ValueError(name+" "+what+", and this geometry has no "
          +"sublattice. On a bipartite lattice, build a cell that fits the "
          +"pattern and label it -- g = g.get_supercell(2) followed by "
          +"g.get_sublattice(), which two-colors the lattice. Otherwise "
          +"write the profile explicitly with add_onsite/add_exchange.")






def set_finite_system(hin,n=1,periodic=False):
  """The finite system of n repetitions of the unit cell (a number, or one
  per direction). It is open, with every hopping that leaves it cut, or with
  periodic=True it closes on itself, so that a hopping that leaves through
  one side comes back through the opposite one, and its spectrum is the one
  of the crystal on the k-mesh of n points per direction"""
  h = hin.get_supercell(n).get_multicell() # a copy, every hopping in a list
  if periodic: # the hoppings to every cell end in the only one there is
      for t in h.hopping: h.intra = h.intra + t.m
  # the interaction follows the hoppings: an open cluster keeps the cell
  # (0,0,0) only, and a periodic one folds the images of every cell onto it
  from .htk.supercell import map_interaction
  if periodic:
      def fold(v):
          out = 0
          for m in v.values(): out = out + m
          return {(0,0,0):out}
      map_interaction(h,fold)
  else: map_interaction(h,lambda v: {d:m for d,m in v.items()
      if d==(0,0,0)})
  h.dimensionality = 0 # put dimensionality = 0
  h.geometry.set_finite() # and of the geometry
  h.is_multicell = False
  h.hopping = []
  return h
  
# remove spin degree of freedom
des_spin = increase_hilbert.des_spin


def shift_fermi(h,fermi):
    """ Moves the fermi energy of the system, the new value is at zero"""
    r = h.geometry.r # positions
    n = len(r) # number of sites
    if checkclass.is_iterable(fermi): # iterable
      if len(fermi)==n: # same number of sites
        m = sparse_diag([fermi],[0])
        require_hermitian_term(h,m,"the onsite energy")
        h.intra = h.intra + h.spinless2full(m)
      else:
          raise ValueError("a site-dependent Fermi energy needs one value per "
                  "site")
    elif not callable(fermi) and not h.has_eh:
      # the same shift on every orbital, the sum spinless2full gives for a
      # normal Hamiltonian. A sparse identity keeps the result of the sum
      # as before, a numpy.matrix for a dense intra and a sparse matrix for
      # a sparse one, without building the spinful matrix each time; this
      # runs once per iteration of a mean-field loop
      from scipy.sparse import identity
      require_hermitian_term(h,np.array([[fermi]]),"the onsite energy")
      h.intra = h.intra + fermi*identity(h.intra.shape[0],format="csc")
      return
    else:
      rc = [i for i in range(n)]  # index
      datatmp = [] # data
      for i in range(n): # loop over positions 
        if callable(fermi): fshift = fermi(r[i]) # fermi shift
        else: fshift = fermi # assume it is a number
        datatmp.append(fshift) # append value
      m = csc_matrix((datatmp,(rc,rc)),shape=(n,n)) # matrix with the shift
      require_hermitian_term(h,m,"the onsite energy")
      h.intra = h.intra + h.spinless2full(m) # Add matrix 
      return


def first_neighborsnd(h):
  """ Gets a first neighbor hamiltonian"""
  r = h.geometry.r    # x coordinate 
  g = h.geometry
# first neighbors hopping, all the matrices
  a1, a2 = g.a1, g.a2
  def gett(r1,r2):
    """Return hopping given two sets of positions"""
    from . import neighbor
    pairs = neighbor.find_first_neighbor(r1,r2)
    if len(pairs)==0: rows,cols = [],[]
    else: rows,cols = np.array(pairs).T # transpose
    data = np.array([1. for c in cols])
    n = len(r1)
    m = csc_matrix((data,(rows,cols)),shape=(n,n),dtype=np.complex128)
    m = h.spinless2full(m) # add spin degree of freedom if necessary
    if h.is_sparse: return m
    else: return m.todense()
  if h.dimensionality==0:
    h.intra = gett(r,r)
  elif h.dimensionality==1:
    h.intra = gett(r,r)
    h.inter = gett(r,r+a1)
  elif h.dimensionality==2:
    h.intra = gett(r,r)
    h.tx = gett(r,r+a1)
    h.ty = gett(r,r+a2)
    h.txy = gett(r,r+a1+a2)
    h.txmy = gett(r,r+a1-a2)
  else:
      raise ValueError("the non-multicell first-neighbor hopping is only "
              "implemented up to 2d")



from .bandstructure import lowest_bands






from .neighbor import parametric_hopping
from .neighbor import parametric_hopping_spinful
from .neighbor import generate_parametric_hopping




from .superconductivity import project_electrons
from .superconductivity import project_holes
from .superconductivity import get_eh_sector_odd_even


from .htk.kchain import kchain



# import the function written in the library
from .kanemele import generalized_kane_mele
from .htk.modify import modify_hamiltonian_matrices

from . import inout

def load(input_file="hamiltonian.pkl"):  return inout.load(input_file)


def print_hopping(h):
    """Print all the hoppings in a user friendly way"""
    from pandas import DataFrame
    def pprint(m): 
        if np.max(np.abs(m.real))>0.00001: print(DataFrame(m.real))
        if np.max(np.abs(m.imag))>0.00001: print(DataFrame(m.imag*1j))
        print("\n")
    print("Onsite")
    pprint(h.intra)
    if h.dimensionality==0: return
    h = h.get_multicell()
    for t in h.hopping:
        print("Hopping",t.dir)
        pprint(t.m)




from .htk.dummy import generate_dummy_hamiltonian
generate_hamiltonian_from_dict = generate_dummy_hamiltonian


