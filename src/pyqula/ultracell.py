"""The ultracell, or ultra long-range method: a supercell whose potential,
exchange field, hoppings or pairing change slowly from cell to cell, solved
in the Bloch states of its unit cell.

At a Bloch momentum k_S of the supercell, the Bloch states of the unit cell
at the folded momenta p_q = (k_S+q)/n diagonalize the clean supercell. The
ultracell keeps those with energy up to emax and diagonalizes the modulated
supercell in that basis, a matrix of the band energies on the diagonal plus
the modulation projected on the states. With every state kept (emax=None)
the result is the supercell exactly; with a cut, the one approximation is
that the states above emax do not take part in the modulated states.

A window (emin,emax) also freezes the states below emin: they are full,
they do not respond to the modulation, and their density matrix is that of
the unit cell tiled on the supercell, so that a deep band only enters the
lattice-periodic part of the density (ultracelltk/meanfield.py,
frozen_entries). The paper below has no such frozen states; they are an
extension of ours.

The modulation is given in one of two ways. The projection takes the
modulated supercell hs, built with the methods of any supercell, and
projects it on the basis (ultracelltk/matrix.py), so every term pyqula can
put on a supercell works. The harmonic route takes the size of the
supercell and an onsite potential and an exchange field as functions of
position, and keeps only their harmonics over the cells
(ultracelltk/harmonic.py), so the supercell Hamiltonian is never built and
a modulation with a few harmonics gives a matrix sparse in blocks, for the
KPM and ARPACK routes of the observables.

u.get_mean_field_hamiltonian() runs the mean field of scftk on the
supercell with integration="ultracell" (ultracelltk/meanfield.py), so the
density matrix, the Fermi level and the band energy of every iteration come
from the ultracell states.

The method is that of T. Mueller, S. Sharma, E. K. U. Gross and
J. K. Dewhurst, Phys. Rev. Lett. 125, 256402 (2020), arXiv:2008.12573,
written for a tight-binding basis, where the unit-cell states at every
folded momentum are one small diagonalization each. The roadmap is
future_development/ultra_long_range.md.
"""

import numpy as np

from .ultracelltk import basis as basistk
from .ultracelltk import matrix as matrixtk
from .ultracelltk import harmonic as harmonictk
from .ultracelltk import observables


class Ultracell():
    """A supercell hs of the unit cell h, solved in the Bloch states of h
    with energy up to emax. Built by h.get_ultracell(hs,emax=...).

    hs is the modulated supercell Hamiltonian (the projection), or the size
    of the supercell, a number, one per direction or an integer matrix M as
    h.get_supercell takes it, with the modulation given by onsite= and
    exchange= (the harmonic route). These take what hs.add_onsite and
    hs.add_exchange take, a callable of the position, one value or one
    value per site, evaluated on the positions of the supercell geometry
    that h.get_supercell would give, and the result is the one of the
    projection of that supercell, to rounding. The harmonic route never
    builds the supercell Hamiltonian, so it has no get_vev and no mean
    field, which need it. u.modulation is None for the projection, and the
    harmonics (ultracelltk.harmonic.HarmonicModulation) otherwise.

    window=(emin,emax) is the cut on both sides, either entry None for an
    open side, and emax=x is the same as window=(None,x); giving both is a
    ValueError. The window is in the energies of the clean unit cell h, as
    emax is. The states below emin are frozen: they are full in the density
    matrix, the expectation values and the band energy, which add their
    part, and they are not solved, so the spectral routines give no weight
    outside the window. A frozen state does not respond to the modulation.
    u.window, u.emin and u.emax keep the window.

    For a Nambu (BdG) hs the cut is measured from the zero of the BdG
    Hamiltonian and is symmetric: emax=x keeps the BdG states with
    |E|<=x, the window (-x,x), and a window with emin != -emax is a
    ValueError, since its kept states would not be closed under
    particle-hole symmetry. The BdG states below -x are frozen, with their
    anomalous part. With rebuild_basis=True the states are those of the
    lattice-periodic part of hs, counted by energy and not by index.

    rebuild_basis=True takes, at each folded momentum, the states of the
    lattice-periodic part of hs instead of those of h, as many frozen and
    as many kept as the window holds in h. This is the default of the mean
    field, whose lattice-periodic part (a uniform moment) can be large;
    with every state kept the two bases span the same space"""
    def __init__(self,h,hs,emax=None,window=None,rebuild_basis=False,
            onsite=None,exchange=None):
        from .hamiltonians import Hamiltonian
        if not isinstance(hs,Hamiltonian): # the harmonic route
            self._init_harmonic(h,hs,emax,window,rebuild_basis,onsite,
                    exchange)
            return
        if onsite is not None or exchange is not None:
            raise ValueError("onsite= and exchange= give the modulation of "
                    "the harmonic route, with the size of the supercell in "
                    "place of hs; with a supercell Hamiltonian hs, add them "
                    "to it with hs.add_onsite and hs.add_exchange instead")
        if h.non_hermitian or hs.non_hermitian:
            raise NotImplementedError("the ultracell is only implemented for "
                    "Hermitian Hamiltonians")
        self.h = h.copy() # the unit cell, which gives the basis
        self.hs = hs.copy() # the modulated supercell
        self.hs.turn_sparse() # it is only applied to vectors
        if hasattr(self.hs,"ultracell_basis"): del self.hs.ultracell_basis
        self.geometry = self.hs.geometry
        self.modulation = None # the projection of hs
        self.basis = basistk.FoldedBasis(self.h,self.hs,emax=emax,
                window=window)
        self.rebuild_basis = bool(rebuild_basis)
        if self.rebuild_basis: # the states of the periodic part of hs
            self.basis = self.basis.rebuilt(self.hs)
        self.basis.rebuild = self.rebuild_basis
        self.window = self.basis.window
        self.emin,self.emax = self.window
        self._hk = self.hs.get_hk_gen()
    def _init_harmonic(self,h,nsuper,emax,window,rebuild_basis,onsite,
            exchange):
        """The harmonic route: the supercell geometry of size nsuper, and
        the harmonics of onsite and exchange on its positions"""
        if h.non_hermitian:
            raise NotImplementedError("the ultracell is only implemented for "
                    "Hermitian Hamiltonians")
        self.h = h.copy()
        self.hs = None # never built
        self.geometry = harmonictk.supercell_geometry(self.h,nsuper)
        self.basis = basistk.FoldedBasis(self.h,self.geometry,emax=emax,
                window=window)
        self.modulation = harmonictk.HarmonicModulation(self.h,self.basis,
                self.geometry,onsite=onsite,exchange=exchange)
        self.rebuild_basis = bool(rebuild_basis)
        if self.rebuild_basis: # the states of h plus the uniform part
            self.basis = self.basis.rebuilt_from_hoppings(
                    self.modulation.periodic_hoppings(self.h))
        self.basis.rebuild = self.rebuild_basis
        self.window = self.basis.window
        self.emin,self.emax = self.window
    def require_supercell(self,what):
        """Raise for what (a noun phrase) when the ultracell has no
        supercell Hamiltonian, as one of the harmonic route has not"""
        if self.hs is None:
            raise NotImplementedError(what+" needs the supercell "
                    "Hamiltonian, which the harmonic route (the ultracell "
                    "of a size with onsite= and exchange=) never builds; "
                    "build hs = h.get_supercell(...), add the modulation "
                    "to it and call h.get_ultracell(hs)")
    def hk(self,kS):
        """Bloch Hamiltonian of the supercell at kS"""
        self.require_supercell("the Bloch Hamiltonian of the supercell")
        return self._hk(basistk.pad3(kS))
    def matrix(self,kS,E,U,valid,sparse=False):
        """The ultracell matrix at kS on the kept states E,U,valid of
        self.basis.states(kS): the projection of the supercell, a dense
        array, or the harmonics of the modulation, a csc matrix with
        sparse=True and a dense array otherwise"""
        if self.modulation is None:
            return matrixtk.ultracell_matrix(self.basis,self.hk(kS),kS,E,U,
                    valid)
        return harmonictk.harmonic_matrix(self.basis,self.modulation,E,U,
                valid,sparse=sparse)
    def get_hk_gen(self):
        """Function of the Bloch momentum of the ultracell (reduced
        coordinates of the supercell) returning the ultracell matrix, the
        supercell Hamiltonian in the kept folded Bloch states"""
        def f(kS):
            E,U,valid = self.basis.states(kS)
            return self.matrix(kS,E,U,valid)
        return f
    def get_kdos_bands(self,**kwargs):
        return observables.kdos_bands(self,**kwargs)
    def get_dos(self,**kwargs):
        return observables.dos(self,**kwargs)
    def get_ldos(self,**kwargs):
        return observables.ldos(self,**kwargs)
    def get_vev(self,operator=None,**kwargs):
        self.require_supercell("get_vev")
        return observables.vev(self,operator=operator,**kwargs)
    def get_harmonics(self,values):
        return observables.harmonics(self,values)
    def get_mean_field_hamiltonian(self,return_total_energy=False,
            rebuild_basis=True,**kwargs):
        """Self-consistent mean field of the supercell, with the density
        matrix, the Fermi level and the band energy of every iteration
        computed in the ultracell states (integration="ultracell"). It takes
        the keywords of h.get_mean_field_hamiltonian(): U, V1, V2, V3, Vr,
        and for a spinful one the spin-spin exchange J1, J2, J3, Jr (J1x,
        J1y, J1z), filling or mu, mf, nk (the mesh of the ultracell, 1 by
        default), T, mix, maxerror, maxite, ...
        Returns the Ultracell of the converged mean-field supercell, with
        the same window and the basis of the loop (rebuilt from the
        converged supercell with rebuild_basis=True, the clean one
        otherwise, whatever the basis of this ultracell), and its total
        energy with return_total_energy=True. The frozen states of a
        window follow the basis: with the rebuilt one they are rebuilt at
        every iteration, from the same diagonalization as the kept ones,
        and they enter the lattice-periodic part of the mean field only.

        A spinful supercell runs on the sparse engine of the spin-spin mean
        field (scftk.spinspin), a spinless one on the sparse loop of
        scftk.densitydensity_kpm. Both keep the interaction, the density
        matrix and the mean field as sparse matrices, so the loop needs no
        dense matrix of the supercell; what grows with the size is the
        ultracell matrix of the kept states.

        rebuild_basis=True (the default) rebuilds the basis at every
        iteration from the lattice-periodic part of the current
        Hamiltonian, with the same number of states per folded momentum.
        With False the basis stays the one of the clean unit cell, which
        with a cut misses a uniform order: for the antiferromagnet of
        graphene at U=3t, cut at emax=0.5, the moment came out 0.41 off
        with the clean basis and 0.004 off with the rebuilt one.

        A Nambu (BdG) supercell takes the cut |E|<=emax on the BdG states
        of the lattice-periodic part of each Hamiltonian, shifted by its
        chemical potential, counted again by energy at every iteration,
        and the Fermi level of a filling from superscf.BdGFermiLevel, the
        electrons being solved in a folded basis of their own. The frozen
        BdG states carry their anomalous part, so a uniform paired state
        is exact for any emax. With a cut it needs rebuild_basis=True: the
        clean basis is centered on the chemical potential of h, which the
        loop moves. Two limits are worth knowing: the frozen states do not
        respond, so the modulated part of the pairing converges only about
        logarithmically in emax (a pair density wave with no uniform part
        needs a table of results in emax), and the count by energy can
        change the number of kept states by a multiplet between iterations"""
        self.require_supercell("the mean field")
        if "integration" in kwargs:
            raise ValueError("the ultracell sets integration=\"ultracell\" "
                    "itself; do not pass integration")
        if self.hs.has_eh and self.basis.has_cut and not rebuild_basis:
            raise NotImplementedError("the Nambu mean field of an ultracell "
                    "with a cut is only implemented with rebuild_basis=True: "
                    "the cut |E|<=emax is measured from the chemical "
                    "potential, which moves in the loop, and the clean basis "
                    "is centered on the one of the unit cell")
        exchange = [k for k in ("J1","J2","J3","Jr","J1x","J1y","J1z")
                if kwargs.get(k) is not None and np.any(kwargs.get(k)!=0.)]
        if len(exchange)>0 and not self.hs.has_spin:
            from . import check
            check.require_spin(self.hs,"the spin-spin exchange "
                    +str(exchange))
        hs = self.hs.copy()
        # the electrons of a Nambu supercell, for the Fermi level of their
        # normal state (ultracelltk.meanfield.SparseBackend.normal_fermi)
        normal = basistk.electron_basis(self.h,hs,self.window) \
                if hs.has_eh else None
        hs.ultracell_basis = basistk.FoldedBasis(self.h,hs,
                window=self.window)
        hs.ultracell_basis.rebuild = bool(rebuild_basis)
        hs.ultracell_basis.normal = normal
        kwargs.setdefault("nk",1)
        out = hs.get_mean_field_hamiltonian(integration="ultracell",
                return_total_energy=return_total_energy,**kwargs)
        h2,etot = out if return_total_energy else (out,None)
        u2 = Ultracell(self.h,h2,window=self.window,
                rebuild_basis=rebuild_basis)
        if return_total_energy: return u2,etot
        return u2


get_ultracell = Ultracell

# the docstrings of the delegators are those of the routines they call
for _name,_f in [("get_kdos_bands",observables.kdos_bands),
        ("get_dos",observables.dos),("get_ldos",observables.ldos),
        ("get_vev",observables.vev),("get_harmonics",observables.harmonics)]:
    getattr(Ultracell,_name).__doc__ = _f.__doc__
