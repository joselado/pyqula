"""AndersonLatticeHamiltonian: the slave-rotor mean field of an Anderson
(periodic Anderson) lattice with a finite Hubbard repulsion of the
localized orbitals, which gives the heavy bands and the Hubbard bands
together.

The Kondo lattice mean field (kondolattice.py) holds exactly one fermion
on every localized orbital, so it has no charge fluctuations of the
orbital and no Hubbard bands: the weight of f is only in the hybridized
heavy bands near the Fermi level. Here the orbital has a finite U, and its
electron is written as a spinon times a rotor, f = s e^{-i theta}, with
the charge of the orbital carried by the angular momentum of the rotor
(Florens and Georges, arXiv:cond-mat/0404334). In the simplest mean field
the spinons hybridize with the conduction electrons into the heavy bands,
with a hybridization renormalized by X = <e^{-i theta}>, and each rotor
carries the charge gap. The f spectral function is then the heavy band
with a weight Z = |X|^2 plus two Hubbard bands at about -U/2 and +U/2 from
the level of the orbital, with the rest of the weight. At large U the
spinon bands go to those of the Kondo lattice mean field with
J = 8 t^2/U, and in the atomic limit the spectrum is the exact one. A
slave-boson saddle point of Kotliar and Ruckenstein gives the heavy band
but no Hubbard bands, and the Hubbard-I approximation gives the Hubbard
bands without a Kondo resonance; this mean field has both. Its Hubbard
bands alone would be as narrow as the heavy band, so the spectral
function gives every Hubbard pole the width of the golden rule, the decay
of an empty or doubly occupied orbital into the conduction electrons (see
kondotk/rotorspectrum.py). See scftk/andersonlattice.py for the equations
of the loop."""
import numpy as np

from .hamiltonians import Hamiltonian, _mean_field_scf_result
from .kondolattice import (closed_cluster, fuse_localized_orbitals,
        pairs_after_removal, require_normal_spinful,
        require_onsite_coupling, supercell_of_lattice)
from .scftk.andersonlattice import anderson_lattice_mean_field


class AndersonLatticeHamiltonian(Hamiltonian):
    """An Anderson lattice built from a conduction-electron Hamiltonian hc,
    with one localized spinful orbital f on top of every site of hc, in
    the slave-rotor mean field (see the module docstring).

        from pyqula import geometry
        from pyqula.andersonlattice import AndersonLatticeHamiltonian
        hc = geometry.chain().get_hamiltonian(has_spin=True)
        h = AndersonLatticeHamiltonian(hc)
        h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.8, nk=100)
        h2.quasiparticle_weight   # Z = |<e^{-i theta}>|^2 per orbital
        h2.f_occupation           # <n_f> per orbital
        (ks, es, A) = h2.get_composite_spectral_function(nk=100)
        A["ff"]                   # heavy band with weight Z and Hubbard bands

    The interaction is ef n_f + (U/2)(n_f - 1)^2 on every orbital, so ef=0
    is particle-hole symmetric; ef = eps_d + U/2 for the form
    eps_d n_f + U n_up n_dn. The hybridization V is a number, the onsite
    one t f^dag c, or a function V(rc, rm) of the position of a conduction
    site and of the orbital, the form factor of the orbital, for every bond
    up to rcut. `fermi=` holds the chemical potential (0 by default), and
    `electrons=` the number of electrons, conduction and f together, per
    unit cell or in the whole of a finite system, and the loop finds the
    chemical potential. For an open chain of 10 sites with one hole::

        g = geometry.chain().get_supercell(10)
        g.dimensionality = 0
        h = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
        h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.8, electrons=19)
        h2.fermi    # the chemical potential found

    A hopping between the f orbitals is `tff=`, a number for first-neighbor
    moments or a function tff(ra, rb) of two positions; the spinons hop
    with tff conj(X_a) X_b, so at large U the f hopping is suppressed by Z.
    A Zeeman field, or another onsite term, is added to this Hamiltonian
    before the loop, as for KondoLatticeHamiltonian. A hopping of an f
    orbital written there is refused, since on the fused geometry a term
    such as a Rashba coupling reaches the f orbitals too; a term for the
    conduction electrons goes into hc. See
    scftk.andersonlattice.anderson_lattice_mean_field for the keywords
    (U, V, ef, tff, rcut, fermi, electrons, mf, nk, mix, tol, maxiter,
    T)."""

    def __init__(self, hc=None):
        super().__init__(None)
        if hc is None: return
        fuse_localized_orbitals(self, hc, "AndersonLatticeHamiltonian")

    def get_supercell(self, nsuper, **kwargs):
        """The supercell, as Hamiltonian.get_supercell, with a localized site
        on top of every conduction site that has one in the unit cell. It
        is a lattice of the same model, whose mean field is then run in
        the larger cell. A converged mean field is refused: see
        kondolattice.supercell_of_lattice"""
        hs = super().get_supercell(nsuper, **kwargs)
        return supercell_of_lattice(hs, self, "AndersonLatticeHamiltonian")

    def set_finite_system(self, n=1, periodic=False):
        """The finite system of n repetitions of the unit cell, as
        Hamiltonian.set_finite_system. With periodic=True, before the mean
        field, the coupling has to be onsite: see
        kondolattice.closed_cluster"""
        hs = super().set_finite_system(n=n, periodic=periodic)
        return closed_cluster(hs, self, periodic)

    def remove_sites(self, store):
        """Keep only the sites where store is 1 (or True), as
        Hamiltonian.remove_sites, in the order of h.geometry: in the cell the
        class builds, the conduction sites first and then the localized
        ones, and in a supercell of n repetitions the same in every unit
        cell. A moment can be removed alone, which leaves its conduction
        site without a Kondo coupling, but not the conduction site of a
        moment that stays, and only before the mean field: see
        kondolattice.pairs_after_removal"""
        pairs = pairs_after_removal(self, store, "AndersonLatticeHamiltonian")
        super().remove_sites(store)
        self._kondo_pairs = pairs

    def get_mean_field_hamiltonian(self, return_total_energy=False, **kwargs):
        require_normal_spinful(self, "AndersonLatticeHamiltonian")
        if hasattr(self, "constraint_lambda"):
            raise ValueError("this AndersonLatticeHamiltonian is a converged "
                    "mean field, which holds the chemical potential, the f "
                    "levels and the multipliers already. Run the loop on the "
                    "lattice before its mean field; mf=(h2.rotor, "
                    "h2.constraint_lambda), with h2 this Hamiltonian, "
                    "starts from its state")
        if callable(kwargs.get("V")):
            require_onsite_coupling(self, "a function V(rc, rm)")
        if np.any(kwargs.get("tff", 0.) != 0.):
            require_onsite_coupling(self, "the f hopping tff")
        scf = anderson_lattice_mean_field(self, self._kondo_pairs, **kwargs)
        if scf.converged:
            h = scf.hamiltonian
            for name in ("rotor", "quasiparticle_weight", "rotor_coupling",
                    "f_occupation", "constraint_lambda", "hubbard_U",
                    "f_level", "anderson_bonds", "electrons",
                    "conduction_electrons"):
                setattr(h, name, getattr(scf, name))
        return _mean_field_scf_result(scf, return_total_energy)

    def get_composite_spectral_function(self, **kwargs):
        """Momentum-resolved spectral functions of the conduction electron
        and of the f electron, f = s e^{-i theta}, a spinon times a rotor,
        of a converged slave-rotor mean field: the heavy bands with the
        weight Z and the Hubbard bands, which do not depend on k in this
        mean field. Call it on the Hamiltonian returned by
        get_mean_field_hamiltonian. Returns (ks, energies, out) with out a
        dictionary with "cc", "ff", "ff_incoherent" and "cf"; see
        kondotk.rotorspectrum.rotor_spectral_function for the keywords
        (kpath, energies, delta, site, nk, and gamma_c and gamma_f for a
        width of the orbitals)."""
        from .kondotk import rotorspectrum
        return rotorspectrum.rotor_spectral_function(self, **kwargs)

    def get_moment_spinchi(self, **kwargs):
        """Dynamical spin susceptibility of a converged slave-rotor mean
        field, the bubble of the spinons and the conduction electrons:
        the spin of the f orbital is the one of its spinon, so it is not
        suppressed by Z. Call it on the Hamiltonian returned by
        get_mean_field_hamiltonian. Returns (energies, chi): chi^{+-} or
        chi^zz between the f orbitals, the conduction orbitals or both,
        one matrix per energy, where chi(0) is the isothermal static
        response for every delta. curie=True returns (energies, chi, C),
        with chi the bubble broadened by delta alone and C the weight at
        zero frequency that it misses, so that the static response is
        chi(0) - C/T. T is the one of
        the loop by default. See kondotk.spinonchi.spinon_spinchi for the
        keywords (q, energies, component, orbitals, site, U, nk, delta, T,
        gamma_c, gamma_f, curie)."""
        from .kondotk import spinonchi
        return spinonchi.spinon_spinchi(self, **kwargs)
