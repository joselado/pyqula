# The twelfth sweep: fifteen areas, bugs and optimizations, 13 December 2026

Fifteen areas of the package were given to one agent each, looking for wrong numbers, crashes
and silent misuse, and for code that can be made faster without changing its numbers. The areas
were grouped by three, and each group ended in a verifier, a different agent that rebuilt every
case from its inputs and computed its own number with its own oracle before reading the number
of the finder. HEAD was f0786e4b for the whole run. The workstation was down, so every
reproduction ran on a laptop, one Python at a time, on systems of a few to a few tens of sites.
A finding marked "reproduced" by its finder was run against an independent oracle (an analytic
limit, a sum rule, a second code path, a supercell, a symmetry); a "candidate" was seen by
reading. Every verdict below quotes the numbers its verifier obtained. The scripts lived in the
session scratchpad and are not kept, so each case is stated with its inputs.

The sweep ran in two parts. A deadline cut it at 08:45, when the first four groups were
verified; the fifth group (the geometry builders, the leaves and the backends) was finished and
verified later the same morning. Of the 96 findings the verifiers confirmed 95 and found one
already recorded. The verifiers of the first four groups ran on Fable, the fifth on Opus. Note
that `backends-2` and `chi-3` are the same defect, `imode="adaptive"`, found by two agents. The
findings are numbered with the confirmed ones first, and inside each set the bugs come before the
optimizations, the most serious first. The id of each finding, which the verifier summaries and
the timing table cite, is on its Status line. The 25 wrong numbers were
repaired the same day, and "Repairs", after the findings, gives what each repair measured,
the changes users will see and what the repairs left open.

Every optimization is a candidate until it is timed. Its finder wrote a script that times the
current path against a prototype of the proposed path, written inside the script, and prints
the largest difference between the two results. The scripts written before 08:16 ran on a
cluster node at 4 threads with BLAS at one thread; the table in "Timings" gives the numbers.
Eight of those scripts were corrected by a verifier after the run. They ran again in a second
job, with every script written later and the two that had hit the time cap, against the same
source (that of 1cbbc80a, before the repairs); the second table gives those numbers.


## 1. bug, wrong number: `scftk/densitydensity.py` (total_energy subtracts the full Hartree+Fock double counting when compute_cross, compute_dd or compute_normal switch part of the decoupling off)

Status (`scf-core-1`): confirmed by the verifier, fixed in 4b576c06 and 997a0d61 (see "Repairs"); the finder marked it reproduced. Area `scf-core`, line 1161, `densitydensity`.

The energy tail of densitydensity.densitydensity adds get_dc_energy(scf.v, dm), which is the double counting of the whole Hartree and Fock decoupling, whatever compute_cross, compute_dd and compute_normal did in the loop. Only compute_anomalous is honoured, at line 1162. So when the loop leaves out the Fock term (compute_cross=False), the Hartree term (compute_dd=False) or the whole normal part of a BdG decoupling (compute_normal=False), the reported energy is <H> minus twice the term that was removed. The state itself is right: it is a stationary point of the functional of the decoupling that was used, with slopes of 3e-10 or less, and only the number is wrong. The KPM tail at densitydensity_kpm.py:400 has the same pattern; it was read and not run. The flags are public keywords of Vinteraction, hubbard and Vinteraction_kpm, and examples/2d/renormalized_AF_QAH, honeycomb_kekule_SC and spontaneous_TS use compute_dd=False.

Case: g = geometry.chain().get_supercell(6); g.set_finite(); h = g.get_hamiltonian(has_spin=True) with onsite energies [0.12,-0.08,0.15,-0.20,0.05,0.10] on the six sites. meanfield.Vinteraction(h, U=2.0, V1=0.8, filling=0.5, nk=1, tol=1e-11, maxiter=20000, mf='ferro', compute_cross=False), and the same call with compute_dd=False. Nambu: the same chain after h.setup_nambu_spinor(), meanfield.Vinteraction(h, U=-2.0, fermi=-0.6, nk=1, tol=1e-11, mix=0.5, mf='swave', compute_normal=False).

Measured: compute_cross=False: total_energy=0.9473324406, while the Hartree-only functional is -0.0474448602. The difference is 0.9948, equal to -E_F (E_F=-0.994777). compute_dd=False: total_energy=-15.0103307976 against the Fock-only functional -7.9334881912. The difference is -7.0768, equal to -E_H (E_H=7.076843). BdG compute_normal=False: total_energy=-2.0389522125 against the pairing-only functional -3.7909842859. The difference is 1.7520, equal to -E_H. As a reference, the full decoupling gives -1.0662489803 against -1.0662489803, and compute_anomalous=False (h0 with add_swave(0.3), U=-1) gives -5.1326101789 against -5.1326101789, both within 2e-12.

Oracle: A Hartree-Fock(-Bogoliubov) functional written by hand from the eigenvectors of the converged 0D Hamiltonian. It contains only the contractions that the loop decouples, and the converged state makes it stationary: the slope along the mean field is 3e-10 or less, so its value is the energy of that state.

Verifier: The energy tail of densitydensity.densitydensity adds get_dc_energy(scf.v, dm), the double counting of the whole Hartree and Fock decoupling, and only compute_anomalous is read there. With part of the decoupling switched off the reported number is neither the functional of the decoupling used nor the full <H> of the state. Three oracles that need no hand-written functional show it: an empty decoupling does not return the free band energy, the Hellmann-Feynman slope fails, and the pairing-only dimer misses its analytic grand potential by exactly U/2. The full decoupling and compute_anomalous=False pass the same checks. The KPM tail (densitydensity_kpm.py, around line 400) has the same line, by reading; The agent did not run it. Nothing in future_development records it, and no test uses these flags with total_energy. System: geometry.chain().get_supercell(6), set_finite, spinful, onsite energies lam*[0.12,-0.08,0.15,-0.20,0.05,0.10], nk=1, tol=1e-11, filling=0.5, mf='ferro'. (1) U=1 only, compute_dd=False: the returned Hamiltonian equals h0 to 1e-17 (collinear state, no Fock term), the free band energy is -6.8851272762 and total_energy is -8.4031873802; the difference -1.518060 is -U sum_i n_up n_dn. (2) U=2, V1=0.8, dE/dlam by central difference (step 1e-3) against <dH0/dlam> in the converged state: full decoupling 0.1385738 against 0.1385738 (1.8e-10); compute_cross=False 0.1203860 against 0.1312241 (1.1e-2); compute_dd=False 0.0063205 against 0.0826715 (7.6e-2). (3) compute_cross=False, from its own sums over the density matrix: reported 0.9473324406, Hartree functional -0.0474448602, full <H> -1.0422221610; the reported value equals <H0> + E_H - E_F to 4e-13. (4) Attractive dimer (2 sites, t=1, Nambu, fermi=0, compute_normal=False, mf='swave'): the BdG level is |U|/2 as it should (1.5 and 2.0), the analytic grand potential is -|U|/2 - 2/|U| = -2.1666666667 (U=-3) and -2.5 (U=-4), and total_energy is -0.6666666667 and -0.5; the differences 1.5 and 2.0 are -U/2, minus the Hartree energy. (5) Nambu chain at fermi=-0.6, U=-2: the slope test passes for the full decoupling (3.5e-8) and for compute_anomalous=False (5.9e-9), and fails for compute_normal=False (0.0129091 against 0.0150500). Severity by the verifier: wrong-number.

Repair proposed: Take the double counting from the mean field that the loop used, not from the full decoupling of scf.v: E = E_band - <MF>/2, with MF the mean field in the returned Hamiltonian (scf.mf, after the flags), which for a quadratic functional is the energy of the decoupling. The repro prints this as E_fix, and it matches the functional in every row, the full decoupling included. A smaller fix is to pass compute_cross, compute_dd and compute_normal to get_dc_energy and to skip the normal double counting when compute_normal=False. The same change is needed at densitydensity_kpm.py:400. Verifier's note: E_band - <MF>/2 with the mean field of the returned Hamiltonian is right because the mean field is linear in the density matrix. It has to keep the conventions of the present tail: the electron sector for the normal part (dm_dc), the biorthogonal branch of get_dc_energy, the shell correction and the T=0 band energy with the density matrix of the loop. The smaller repair, the three flags passed to get_dc_energy and the normal part skipped for compute_normal=False, is enough for this finding. The spinless branch of hubbard that passes compute_cross=False cannot be reached with a nonzero U (reject_spinless_U), so no internal caller is affected.

## 2. bug, wrong number: `scftk/spinspin.py` (constraints= leave the double counting of the unconstrained decoupling, so total_energy is wrong when h0 keeps what the constraint removes)

Status (`scf-core-2`): confirmed by the verifier, fixed in 4b576c06 and 997a0d61 (see "Repairs"); the finder marked it reproduced. Area `scf-core`, line 2093, `_run_anisotropic_scf (energy tail); also densitydensity.densitydensity lines 1161-1167`.

The constraints (no_magnetism, no_SC and the others) project the mean field. The energy tails still subtract the double counting of the full decoupling of the density matrix. In spinspin these are get_dc_energy per channel and get_dc_energy_anomalous(compute_mf(scf.dm)), recomputed without the constraint. In densitydensity they are get_dc_energy and get_mf(scf.v, scf.dm). When h0 itself has the part that the constraint removes (a Zeeman field with no_magnetism, a pairing with no_SC), the density matrix keeps that part. The reported energy is then 2*E_c - <H>, which is neither the energy of the constrained decoupling E_c nor the full expectation value <H> of the state. Two routes to the same state give two energies: no_SC and compute_anomalous=False converge to the same Hamiltonian, and only the second gives the right energy. This matters for the main use of a constraint, which is to compare the energy of a constrained (paramagnetic, normal) state with the unconstrained one, here in a field or with proximity pairing. When h0 is symmetric the density matrix satisfies the constraint and the energy is right. A callback_mf of the caller in VJinteraction has the same problem, by reading.

Case: Normal: the 6-site open chain of scf-core-1 (geometry.chain().get_supercell(6), set_finite, spinful, onsite energies [0.12,-0.08,0.15,-0.20,0.05,0.10]) with h.add_exchange([0,0,0.5]); meanfield.Vinteraction and meanfield.VJinteraction with U=2.0, constraints=['no_magnetism'], filling=0.5, nk=1, tol=1e-11, mf='ferro'. Nambu: the same chain after setup_nambu_spinor() and add_swave(0.3); meanfield.Vinteraction and meanfield.VJinteraction with U=-1.0, constraints=['no_SC'], fermi=-0.6, nk=1, tol=1e-11, mix=0.5; and Vinteraction with compute_anomalous=False instead of the constraint.

Measured: no_magnetism with a field of 0.5: total_energy=-3.5451275028 in both engines. The constrained functional <H0> + U sum_i (n_i/2)^2 gives -3.9732493302 (stationary, slope 2e-12), a difference of 0.4281. no_SC with a pairing of 0.3 in h0: total_energy=-4.9704551555 in both engines, while compute_anomalous=False on the same state gives -5.1326101789, which equals the normal-only functional to 1.6e-12. The difference is 0.16216 = -E_pair (E_pair=-0.162155).

Oracle: Two independent ones. First, the functional of the constrained decoupling written by hand from the eigenvectors, which the state makes stationary to 2e-9. Second, a second code path to the same state: compute_anomalous=False reproduces the no_SC Hamiltonian, and its total_energy matches the functional.

Verifier: The constraints project the mean field, but both energy tails (densitydensity.densitydensity and spinspin._run_anisotropic_scf) subtract the double counting of the unprojected decoupling of the density matrix. When h0 keeps what the constraint removes, the reported energy is 2 E_c - <H>, neither the constrained functional E_c nor the full <H>. Two routes to the same Hamiltonian give two energies, which needs no functional to see. When h0 has no such term the density matrix satisfies the constraint and the energy is right, which is the usual use. Not recorded in future_development. Same 6-site chain. no_SC: h0 with add_swave(0.3), U=-1, fermi=-0.6, mix=0.5, tol=1e-11. constraints=['no_SC'] and compute_anomalous=False return the same Hamiltonian to 1.9e-13, with total_energy -4.9704551555 and -5.1326101789, 0.16215502 apart, in Vinteraction and in VJinteraction. The Hellmann-Feynman slope on the scale of the onsite potential passes for compute_anomalous=False (0.0094624 against 0.0094624, 5.9e-9) and fails for no_SC (0.0020188 against 0.0094624). no_magnetism: U=2, add_exchange([0,0,0.5]), filling 0.5: total_energy -3.5451275028 in both engines, constrained functional <H0> + U sum_i (n_i/2)^2 = -3.9732493302, full <H> = -4.4013711575, so reported = 2 E_c - <H>; the mean field has no spin part (1e-16). With a field 0.3 at 5 electrons the slope on the onsite scale is 0.0645928 against 0.0640437 (5.5e-4) with the constraint and agrees to 7e-11 without it. Severity by the verifier: wrong-number.

Repair proposed: The fix of scf-core-1 covers this case too: E = E_band - <MF>/2 with the mean field after constraints and callbacks (scf.mf). For a linear projection P of a density-density decoupling, <P(MF)>/2 is the interaction energy of the projected density matrix, which is the constrained functional. E_fix in the repro reproduces -3.9732493302 and -5.1326101789. Apply it in the tails of densitydensity.densitydensity, spinspin._run_anisotropic_scf and densitydensity_kpm.densitydensity_kpm. Verifier's note: E_band - <MF>/2 with the projected mean field is the constrained functional only when the constraint is a linear projection that is diagonal in the channels (no_magnetism, no_SC and the similar ones). For an arbitrary callback_mf of the caller it is not the energy of any functional, so the docstring should promise the energy only for the named constraints. Note also that a field along z on this chain gives a magnetization plateau, so a slope in the field itself cannot test the repair; use a parameter that changes the state.

## 3. bug, wrong number: `multicell.py` (The repetition supercell drops every hopping that lands more than 3 supercells away (default ncut=3))

Status (`core-hamiltonian-1`): confirmed by the verifier, fixed in 7cef46e5 (see "Repairs"); the finder marked it reproduced. Area `core-hamiltonian`, line 275, `supercell_hamiltonian`.

multicell.supercell_hamiltonian, which h.get_supercell(n) calls for every repetition (a number or a vector), has the default ncut=3 and skips without a word every hopping whose image lands more than 3 supercells away. A hopping given as a function reaches every cell within rcut=5.0 by default (specialhopping.cells_within, the repair recorded in hopping_range.md), so on a lattice of spacing 1 the unit cell holds hoppings up to |n|=5. Along any direction with n_i=1, and with n_i=2 for |n|>=7, the supercell then loses those hoppings and its bands are not the folded bands of the unit cell. bulk2ribbon ([1,n,1]) and bulk2film ([1,1,n]) are always in that case, and films.py passes ncut=3 explicitly. A Wannier Hamiltonian with R up to 6 is affected the same way. matrix_supercell has no cut, so a matrix supercell of the same Hamiltonian is right while a repetition is wrong.

Case: g = geometry.square_lattice(); tij f(r1,r2) = exp(-|r1-r2|) for |r1-r2|>0.1, else 0; h = g.get_hamiltonian(tij=f, has_spin=False) (its hoppings reach |n|=5); hs = h.get_supercell([2,1]); the eigenvalues of hs at K=(0.13,0.29,0) against those of h at k=((K1+m)/2, K2, 0) for m=0,1. Ribbon: hr = htk.supercell.bulk2ribbon(h, n=3) against the same ribbon built from h.get_multicell().get_supercell([1,3], ncut=10) with the hoppings of nonzero d[1] removed, bands at k=(0.13,0,0). Control: h.get_supercell([[1,1,0],[-1,1,0],[0,0,1]]) against folding.

Measured: Supercell [2,1]: eigenvalues [-0.540580, -0.120060] against the folded unit cell [-0.553755, -0.059742], max difference 0.060. With ncut=10 the difference is 3.6e-16. Ribbon: the default keeps the x directions +-1..+-3 instead of +-1..+-5, bands [-0.361263, 0.177578, 1.413514] against [-0.370340, 0.155980, 1.311399], max difference 0.102. The matrix supercell agrees with folding exactly ([-0.541316, 0.424438] both).

Oracle: band folding: the supercell spectrum at K is the union of the unit-cell spectra at the k that fold onto K; the matrix supercell of the same Hamiltonian as a second code path

Verifier: multicell.supercell_hamiltonian skips every hopping whose image is more than ncut=3 supercells away, with no message, and h.get_supercell(n) with a number or a vector uses that default. A hopping function fills the cells within rcut=5.0, so along a direction that is not repeated the supercell loses the cells 4 and 5. The matrix supercell has no cut and is right. bulk2ribbon and bulk2film go through the same default, and films.py passes ncut=3 itself. A first-neighbor Hamiltonian is not affected. bug_audit_8.md only records that ncut= is refused for a matrix supercell; hopping_range.md does not mention the supercell. geometry.square_lattice(), spinless, tij(r1,r2) = exp(-|r1-r2|) for |r1-r2| > 0.1: the unit cell stores 81 cells up to |n| = 5. Folding oracle from its own Bloch sum over the stored cells, at K = (0.13, 0.29, 0) of the [2,1] supercell: [-0.553755, -0.059742]. h.get_supercell([2,1]): [-0.540580, -0.120060], maxdiff 6.0e-2. The same with ncut=10: maxdiff 3.6e-16. The matrix supercell diag(2,1,1): maxdiff 5.4e-16. First-neighbor control: 4.4e-16. bulk2ribbon(h, n=3) keeps the cells -3 to 3 along the ribbon out of -5 to 5 (The agent checked the kept cells, not the ribbon bands). Severity by the verifier: wrong-number.

Repair proposed: Keep every hopping by default, as matrix_supercell does: make ncut=None mean no cut (or derive the range from the hoppings), and drop the explicit ncut=3 of films.py. The vectorized builder of core-hamiltonian-5 has no cut and fixes both at once; routing repetitions through matrix_supercell with M=diag(n) is the other option. Verifier's note: The vectorized builder of core-hamiltonian-5 agrees with the present one only where the cut does not act, so the two changes should land together with a folding test on a long-range hopping.

Related record: none. Adjacent only: bug_audit_8.md item on htk/supercell.py:45 (ncut= refused for a matrix supercell), which does not mention the truncation of the repetition path

## 4. bug, wrong number: `hamiltonians.py` (get_supercell keeps the unit-cell interaction h.V and h.Vchannels, so the BSE of a supercell of a mean field is silently wrong)

Status (`core-hamiltonian-2`): confirmed by the verifier, fixed in 640b0cc3 (see "Repairs"); the finder marked it reproduced. Area `core-hamiltonian`, line 835, `Hamiltonian.get_supercell (multicell.supercell_hamiltonian line 245, htk.supercell.matrix_supercell line 164)`.

Both supercell builders start from h.copy() and replace the geometry and the hopping matrices, but h.V (the interaction a mean field converged with, a dictionary of orbital-basis matrices keyed by cell) and h.Vchannels keep the shape of the unit cell. The consumers that read the interaction off the Hamiltonian (bsetk.interaction.bare_interaction for get_exciton_energies and get_bse, the TDHF and pair-basis magnons, screening) take it as the interaction of the supercell with no shape check and no error. A supercell of a converged mean field is a natural input (a folded charge order, a cross-check by folding), and the result is a different spectrum with nothing said. set_finite_system with n>1 goes through get_supercell and keeps V the same way.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(); hmf = h.get_mean_field_hamiltonian(U=3.0, filling=0.5, mf="antiferro", nk=6) (hmf.V = {(0,0,0): kron(I_2, b)}, b = [[0,1.5],[1.5,0]]); hmf.get_exciton_energies(nk=4, n=6); hs = hmf.get_supercell(2) and also hmf.get_supercell([[2,0,0],[0,2,0],[0,0,1]]); hs.get_exciton_energies(nk=2, n=6). Oracle: hs2 = hs.copy(); hs2.V = {(0,0,0): kron(I_8, b)}, the same onsite interaction on every site of the supercell; hs2.get_exciton_energies(nk=2, n=6).

Measured: hs.V keeps the shape (4,4) next to a 16x16 Hamiltonian, and hs.Vchannels is carried too. Lowest three excitons: unit cell at nk=4, Q=0: 0.401273, 0.401273, 1.402098. Supercell 2x2 at nk=2, Q=0, interaction replicated: 0.401273, 0.401273, 1.402098 (agreement 6e-15). Supercell with the inherited V: 1.327912, 1.327912, 2.037522, the same for the repetition and the matrix path. The supercell at Q=0 also holds the folded finite-Q excitons, so only the lowest levels are compared. The effect of the carried Vchannels on the magnons was not run.

Oracle: supercell folding: the 2x2 supercell at nk=2 is the unit cell on the 4x4 mesh, so its Q=0 excitons contain the unit-cell Q=0 excitons at nk=4; the same supercell with the interaction replicated reproduces them

Verifier: Both supercell builders copy the Hamiltonian and replace geometry and hoppings, and h.V and h.Vchannels keep the shape of the unit cell. bsetk.interaction.bare_interaction reads h.V with no shape check, and the kernel sums over the stored entries of W, so a 4x4 interaction on 16 orbitals acts on the first unit cell only and the result is a different spectrum with no message. The agent's oracle is a second code path, the mean field run on the supercell itself, which stores its own 16x16 interaction. bse_excitons.md tests folding only for a supercell built before the mean field and for the screened W. Honeycomb lattice, spinful, get_mean_field_hamiltonian(U=3.0, filling=0.5, mf='antiferro', nk=6): h.V has shape (4,4). Unit cell, get_exciton_energies(nk=4, n=6): 0.401273, 0.401273, 1.402098, then 2.411844. Route A, hmf.get_supercell(2): dimension 16, h.V still (4,4). Route B, h.get_supercell(2).get_mean_field_hamiltonian with nk=3: h.V is (16,16), and its bands equal those of route A to 2.7e-15 at k = (0.17, 0.31, 0). Excitons at nk=2: route B 0.401273, 0.401273, 1.402098, 1.461512 (six times), ..., and each unit-cell level is in it to 1.4e-14. Route A 1.327912, 1.327912, 2.037522, 2.234274, ..., 0.93 away for the lowest pair. The matrix supercell [[2,0,0],[0,2,0],[0,0,1]] gives the same wrong levels as route A. With screening='rpa' route A raises a shape error (4x4 for 8 sites). Severity by the verifier: wrong-number.

Repair proposed: In get_supercell, build the supercell of h.V and of every matrix of h.Vchannels with the same scatter as the hoppings (they are cell-keyed dictionaries in the same orbital basis), or set both to None so that the consumers raise their 'carries no interaction' error. Check the other transformations that change the basis and keep V (set_finite_system, remove_spin, turn_nambu) for the same thing. Verifier's note: Scatter h.V and every matrix of h.Vchannels as the hoppings. Until then a shape check in bare_interaction, like the one of the screening path, turns the silent number into a refusal. The effect of the carried Vchannels on the magnon routines was not run by the finder or by me.

Related record: none (bse_excitons.md tests supercell folding only for a supercell built before the mean field, and its 'Supercells are the wrong shape' section is about the quantics solver)

## 5. bug, wrong number: `chitk/chiAB.py` (get_chi of a Nambu Hamiltonian takes the identity as the density, so a superconductor has no static charge response)

Status (`chi-1`): confirmed by the verifier, fixed in 37326c2c (see "Repairs"); the finder marked it reproduced. Area `chi`, line 214, `chiAB_q`.

chiAB_q reads A=B=None as the density response and uses the identity of the whole Hilbert space. For a Hamiltonian with the electron-hole degree of freedom the identity is not the density. In the Nambu basis (c_up, c_dn, c^dag_dn, -c^dag_up) the density is tau_z/2 plus a constant, and the Lindhard sum over every BdG state counts each transition twice, so the physical response is (1/2) chi(tau_z P_i, tau_z P_j). With the identity, two different BdG states at the same k have no matrix element, so at q=0 only the f'(E) of each state survives, and in a gapped superconductor the static response goes to zero while the compressibility stays finite. In the normal state written in the Nambu basis the result is exactly twice the density response at w=0, and chi(w)+conj(chi(-w)) at finite w. There is no guard, unlike kpm_chi and chiAB_matrix_ksum, which refuse has_eh. h.get_chi, chiAB, chi_AB_RPA with the default operators, densitychi_RPA, plasmon_bands and rpa_kernel_poles all inherit it.

Case: Superconductor: h = geometry.chain().get_hamiltonian(has_spin=True); h.add_onsite(0.4); h.setup_nambu_spinor(); h.add_swave(0.3); h.get_chi(q=[0.], energies=[0.], nk=400, delta=1e-9, T=0.02). Oracle: the electron density n = (1/nk) sum over BdG states of f(E) times the weight on the 'electron' projector, differentiated against a uniform onsite potential v added before setup_nambu_spinor (central difference, step 1e-5). Normal state: the same chain with add_onsite(0.4) only, then setup_nambu_spinor() without pairing, get_chi(q=[0.17], nk=40, delta=0.05, T=0.05, energies=[0., 0.3, -0.3]) against the chain without setup_nambu_spinor.

Measured: Superconductor: get_chi(q=0,w=0) = -1.98e-6, against dn/dV = -0.331783 from the finite difference. (1/2) chiAB_q with pAs=pBs=[tau_z] (electron projector minus hole projector) gives -0.3317826327, equal to the finite difference to 2e-11; chiAB_q with the electron projector alone gives -0.16589. Normal state in the Nambu basis: get_chi = -0.72415 against -0.36208 without the Nambu doubling (ratio 2.000 at w=0), and -0.7435+0.00665i at w=0.3, which is chi(0.3)+conj(chi(-0.3)) of the plain chain.

Oracle: finite difference of the electron density against a uniform onsite potential at fixed pairing; the same normal state without the Nambu doubling

Verifier: chiAB_q takes the identity of the whole Hilbert space for A=B=None, also when h.has_eh, and there is no guard. The agent compared with the closed-form BCS response of the chain, computed in plain numpy without pyqula. The static q=0 response of the gapped chain is 2e-6 where the compressibility is -0.3318, and at q=0.17 it is -0.591 where the BCS Lindhard sum with the tau_z vertex gives -0.369. Half of chi(tau_z,tau_z) reproduces BCS to 1e-15 at both q. In the normal state in the Nambu basis the result is twice the plain one at w=0. No record, no test and no guide text cover a Nambu charge response; charge-response.md only lists Nambu operators as possible A and B. Chain, has_spin=True, add_onsite(0.4), setup_nambu_spinor(), add_swave(0.3); the BdG levels are +-sqrt(xi^2+0.09) with xi=2cos(2 pi k)+0.4, checked at three k. T=0.02, nk=400, delta=1e-9. q=0: get_chi = -1.979e-6; BCS dn/dV = -(1/N) sum [D^2/E^3 tanh(E/2T) + xi^2/E^2 sech^2(E/2T)/(2T)] = -0.33178263273469; (1/2) chiAB_q(pAs=pBs=[tau_z]) = -0.33178263273469. q=0.17: get_chi = -0.59101; own 2x2 Nambu Lindhard sum with the tau_z vertex = -0.36887555513681; (1/2) chi(tau_z,tau_z) = -0.36887555513681. Normal state, q=0.17, nk=40, delta=T=0.05: plain -0.36208, Nambu -0.72415 at w=0 (ratio 2.0000), and -0.74350+0.00665i at w=0.3, equal to chi(0.3)+conj(chi(-0.3)) of the plain chain.

Repair proposed: In chiAB_q, when h.has_eh and A=B=None, take A=B=tau_z (the 'electron' projector minus the 'hole' projector) and multiply the response by 1/2, or refuse has_eh with A=None as kpm_chi does. A named operator on a Nambu Hamiltonian needs its form on the whole Nambu space and the same factor 1/2, see chi-2. A one-case test: the static q=0 response of the superconducting chain equals the finite-difference compressibility. Verifier's note: tau_z with the factor 1/2 is right at q=0 and at finite q for this singlet chain. The refusal, as kpm_chi does, is the smaller change if the maintainer does not want the Nambu charge response.

## 6. bug, wrong number: `chitk/spinchi.py` (The spin response of a Nambu Hamiltonian projects on the electrons and is wrong in the superconducting state)

Status (`chi-2`): confirmed by the verifier, fixed in e31aec0c (see "Repairs"); the finder marked it reproduced. Area `chi`, line 517, `_full_spin_operators`.

_full_spin_operators multiplies sx, sy and sz by the electron projector when h.has_eh. The comment above it calls this a workaround that ignores the electron-hole components. In the superconducting state the error is the size of the answer. In the Nambu basis of the package the spin operator acts as sigma/2 on the electron block and on the hole block alike (the diagonal of h.get_operator('sz')/2 is 0.5, -0.5, 0.5, -0.5), so the physical response is (1/2) chi of the operator on the whole space. The electron projection does not commute with the BdG Hamiltonian, so it adds interband BdG pairs with no physical meaning: a fully gapped singlet superconductor at T far below the gap gets a finite static spin susceptibility where the Yosida value is zero. The same operators feed get_spinchi_full, get_iets_ldos, get_qdos_iets and magnon_bands on a Nambu Hamiltonian, with and without RPA. In the normal state the projection is exact, which is why nothing caught it.

Case: h = geometry.chain().get_hamiltonian(has_spin=True); h.add_onsite(0.4); h.add_exchange([0.,0.,b]) with b=0 (and b=+-1e-5 for the finite difference); h.setup_nambu_spinor(); h.add_swave(0.3); h.get_spinchi_full(RPA=False, q=[0.], energies=[0.], nk=400, delta=1e-9, T=T), element [0,2,2] (zz of the single site). Oracle: <Sz> = (1/nk) sum over BdG states of f(E) <a|sz*electron/2|a>, and chi = d<Sz>/d(2b) since add_exchange adds b*sigma_z = 2b*Sz.

Measured: T=0.1: get_spinchi_full zz = -0.050737; finite difference -0.018468; (1/2) chiAB_q with pAs=pBs=[h.get_operator('sz')/2 on the whole Nambu space] = -0.018468, equal to the finite difference to 2.5e-11. T=0.005: get_spinchi_full zz = -0.041473, finite difference 0.0, (1/2) chi of the whole-space operator 3e-35.

Oracle: finite difference of the magnetization against a Zeeman field at fixed pairing (Yosida function, zero in a gapped singlet state at low T)

Verifier: _full_spin_operators multiplies sx, sy, sz by the electron projector for has_eh, and the comment above it says this is technically not correct. No record in future_development decides it; the only Nambu refusals recorded (magnons_tdhf.md, open_items.md) are for an interaction between sites. Against the Yosida function in plain numpy the error is the size of the answer: a finite response at T far below the gap where it must vanish. Half of the response of the operator on the whole Nambu space reproduces Yosida to 1e-16 for sx, sy and sz, and the BCS sum with coherence factors at q=0.17. Same chain as chi-1, nk=400, delta=1e-9, get_spinchi_full(RPA=False, q=[0.], energies=[0.]). T=0.1: xx=yy=zz = -0.0507373; Yosida (1/2)(1/N) sum f'(E_k) = -0.01846795880342; (1/2) chiAB_q with pAs=pBs=[h.get_operator(name)/2] on the whole space = -0.01846795880342 for name sx, sy and sz. T=0.005: get_spinchi_full = -0.0414728; Yosida -1.4e-26; whole-space operator -3e-35. q=0.17, T=0.1: get_spinchi_full zz = -0.083499; (1/2) whole-space = -0.07468993; own BCS sum with the identity vertex in the (c_k up, c^dag_-k dn) space = -0.07468992.

Repair proposed: For has_eh, use sx/2, sy/2, sz/2 of the whole Nambu space without the electron projector and multiply the bare response by 1/2 before the RPA dressing, which keeps the vertex as it is. The hole block of sx and sy in this basis is sigma_x/2 and sigma_y/2 by the algebra of (c^dag_dn, -c^dag_up); sz was checked numerically, sx and sy should be checked the same way. One test: the static zz response of the gapped superconducting chain at T=0.1 against the finite difference. Verifier's note: The hole block of sx and sy is right as get_operator gives it: the whole-space sx/2 and sy/2 with the factor 1/2 give the Yosida value, so the suggested fix holds for the three components of the bare response. The agent did not check the RPA dressing with this factor.

Related record: none in the records; the code comment at spinchi.py:514 calls the projection a workaround

## 7. bug, wrong number: `topologytk/green.py` (The Berry curvature operator has the opposite sign of h.get_chern(), and its step dk=delta/100 leaves an error that does not shrink with delta)

Status (`topology-1`): confirmed by the verifier, fixed in 366c10b6 (see "Repairs"); the finder marked it reproduced. Area `topology`, line 188, `berry_operator`.

The operator of h.get_operator("berry") (and of "valleyberry" and "szvalleyberry", through operators.get_operator_berry) is built from the raw real-axis integrand fint(e) of berry_green_generator. dOmega_dE_generator multiplies that same integrand by -1, and its comment says the raw one has the opposite sign of the Wilson-loop curvature. berry_operator does not. As a result delta*Re<n|B(k,E_n)|n> tends to -Omega_n/(2 pi), with Omega_n the curvature of topology.berry_curvature and of operator_berry_bands, and the Brillouin-zone integral of the operator over the occupied states is -C where h.get_chern() gives +C. The guide (operators.md) says that this integral is the Chern number. The second part is the step. The derivative is a finite difference of G with dk=delta/100, and G changes on the scale delta/v, so the relative error goes as (v dk/delta)^2 and stays the same as delta goes to zero. At a point of small curvature it gives the wrong sign, even after the sign is fixed. The sparse branch (berry_green_generator_sparse) has the same formula. The agent read it and did not run it, and test_berry_on_kramers_doublets asserts that it equals the dense one.

Case: g=geometry.honeycomb_lattice(); h=g.get_hamiltonian(has_spin=False); h.add_haldane(0.1). (a) f=topology.berry_operator(h,delta=0.02), mean of <occ|f(occ,k=k)|occ> over klist.kmesh(2,nk=24), occ the lower eigenvector. (b) h.get_bands(operator="berry",kpath=[[1/3,1/3,0]],write=False). (c) at k=(0.31,0.17,0), berry_green_generator(h.get_gk_gen(delta=d),k=k,dk=d/r,full=True,gI=exact inverse)(E_occ), Hermitian part, delta*<occ|B|occ>, for d=0.1 and 0.01 and r=100 (the default), 1000, 10000. The same model with a1 and a2 exchanged.

Measured: (a) -0.99959 against h.get_chern(nk=24)=+1.00000; with a1 and a2 exchanged +0.99959 against -1.00000. (b) occupied band at K: -13.360, against the Wilson curvature over 2 pi, +13.436. (c) the Kubo curvature over 2 pi of the occupied band is +0.005250; delta*<B> is +0.002552, -0.005162 and -0.005239 for r=100, 1000, 10000 at delta=0.1, and +0.002586, -0.005171, -0.005249 at delta=0.01.

Oracle: h.get_chern(), topology.berry_curvature (Wilson plaquette) and topology.operator_berry_bands (Kubo), which agree with each other to 1e-5 at every k tested.

Verifier: berry_operator applies the raw fint of berry_green_generator, the quantity whose sign dOmega_dE_generator flips. The agent's own Fukui-Hatsugai-Suzuki sum and its own Kubo sum in plain numpy give C=+1 for the Haldane model, as h.get_chern, and the Brillouin-zone mean of the occupied operator is -0.9996. The step is also confirmed: with dk=delta/100 the value at a point of small curvature is +0.00255 at delta=0.1 and at delta=0.01 alike, where minus the Kubo value is -0.00525, and it converges only at dk=delta/10000. The sparse branch has the same sign and a fixed dk=1e-4, so the agent ran it too. No record covers the sign or the step; degenerate_operators.md is about degenerate levels. The guide (operators.md) says the integral over the occupied states is the Chern number. Honeycomb, has_spin=False, add_haldane(0.1). Own FHS on 24x24: 1.0000000; own Kubo mean over 24x24 divided by 2 pi: 1.0000034; h.get_chern(nk=24): 1.0000000. Mean of <occ|f(occ,k)|occ> with f=topology.berry_operator(h,delta=0.02) over the same mesh: -0.99959. At k=(0.31,0.17): own Kubo Omega/2pi (lattice gauge) = 0.00524994, topology.berry_curvature/2pi = 0.00524997; delta*<occ|B|occ> = +0.002552, -0.005162, -0.005239 for dk=delta/100, /1000, /10000 at delta=0.1 and +0.002586, -0.005171, -0.005249 at delta=0.01; the shipped operator gives +0.002552 and +0.002586. get_bands(operator='berry') at K: -13.360 on the occupied band, own Kubo/2pi +13.436. Sparse copy (turn_sparse) at k=(0.31,0.17): -0.005162 at delta=0.1 and -0.003283 at delta=0.02, against +0.002552 and +0.002585 for the dense one; at K -13.27 against -13.36.

Repair proposed: Build B(k,e) from G at k alone, with dG = G dH G and dH from the finite difference of H(k), as trom of berry_green_kfunction does: B = [-G dHx G dHy G + G dHy G dHx G]/(2 pi). Then no Green's function is differenced, and no step scales with delta. Give it the sign of dOmega_dE_generator (a factor -1), in the dense and in the sparse branch. Default_dk is not enough on its own: at delta/250 the error is still about 0.0012 on a value of 0.0052. A test: the Brillouin-zone mean of the occupied Berry operator equals h.get_chern(). The value 13.6 at K in operators.md and its figure move with the fix. Verifier's note: The dense and the sparse operator do not agree with each other where the curvature is small, since the sparse branch uses dk=1e-4 whatever delta is; test_degenerate_levels compares them where the curvature is large. Building B from G at k alone with dG = G dH G removes the step in both branches.

Related record: none. degenerate_operators.md records the operator on degenerate levels and Green against ED, not its sign against h.get_chern() or the step.

## 8. bug, wrong number: `topologytk/green.py` (spatial_berry_density (integral=False) has the opposite sign of dOmega_dE)

Status (`topology-2`): confirmed by the verifier, fixed in 1fff91a4 (see "Repairs"); the finder marked it reproduced. Area `topology`, line 343, `berry_green_rmap_kpoint`.

With integral=False, the route of topology.spatial_berry_density and of Omega_rmap(integral=False), berry_green_rmap_kpoint returns Re of the diagonal of the raw real-axis integrand of berry_green_generator. This is the same raw quantity whose sign dOmega_dE_generator flips, so the sum over the orbitals is minus dOmega_dE at the same k, energy and broadening. Both use canonical_phase=True. The integral=True branch is right: its sum is 5.900 against the atomic-gauge curvature 5.911 of the quantum geometric tensor at k=(0.31,0.17) on the Haldane model with t2=0.15 and a mass 0.1. It has the same root as topology-1. tests/strain/test_berry_map_buckling.py pins the value of this branch (with operator="valley"), so the fix flips that pinned number.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_haldane(0.1); h.add_sublattice_imbalance(0.05); k=[0.3,0.3,0.]; np.sum(berry_green_rmap_kpoint(h,k=k,integral=False,energy=e,delta=0.05)) against dOmega_dE(h,k=k,e=e,delta=0.05,dk=1e-4), for e=-0.6 and e=-0.5.

Measured: e=-0.6: +1081.168 against -1081.178. e=-0.5: -1948.346 against +1948.318.

Oracle: topologytk.green.dOmega_dE, whose sign is checked against the Wilson Chern number by the test of chern_density (tests/topology/test_berry_density_functions.py).

Verifier: By reading: with integral=False berry_green_rmap_kpoint returns Re of the diagonal of the raw fint, and dOmega_dE_generator returns minus Re of its trace, with the same canonical phase. The sign of a single energy is not decisive, since dOmega/dE changes sign across the band energy, so the agent took the energy integral up to the gap at one k. dOmega_dE integrates to a positive number, as its own atomic-gauge Kubo curvature of the occupied band and as the integral=True branch of the same routine; the raw integrand of integral=False integrates to the opposite. No record. tests/strain/test_berry_map_buckling.py pins a number of this branch with operator='valley', a recorded constant, so it flips with the repair. Honeycomb, has_spin=False, add_haldane(0.1), add_sublattice_imbalance(0.05), k=(0.3,0.3), delta=0.05. sum of berry_green_rmap_kpoint(integral=False) against dOmega_dE(dk=1e-4): +1081.168 against -1081.178 at e=-0.6, -1948.346 against +1948.318 at e=-0.5, -274.853 against +274.847 at the band energy -0.5397. Integral over e from -6 to 0 (1201 points): dOmega_dE +38.276, raw trace -38.276. Own atomic-gauge Kubo curvature of the lower band, checked to be C3 symmetric to 1e-9: 43.36 (6.901 times 2 pi). sum of rmap(integral=True, delta=0.002): +43.16. The difference between 38.3 and 43.4 is likely the broadening delta=0.05; The agent did not check that.

Repair proposed: Return -(1j*fint(energy)).imag, minus Re of the diagonal, in the integral=False branch, and update the pinned number of test_berry_map_buckling.py. A test: the sum over the orbitals equals dOmega_dE at the same k, energy and delta.

## 9. bug, wrong number: `topology.py` (h.get_chern(kmesh=...) is wrong on a mesh with a different number of points along each direction)

Status (`topology-3`): confirmed by the verifier, fixed in 68a71c14 (see "Repairs"); the finder marked it reproduced. Area `topology`, line 479, `mesh_chern`.

With kmesh given, mesh_chern normalizes the sum with klist.infer_kmesh_density and sets the plaquette with klist.infer_kmesh_dk (klist.py, lines 334 to 349). Both assume a square mesh: they take nk=round(sqrt(len(kmesh))) for the two directions. For n1 x n2 points with n1 different from n2 the density is wrong, and the single dk does not close the plaquettes on the mesh. With 96 points (12x8) nk becomes 10, the density 0.009902 against 1/96, a ratio of 0.9506. The Green mode has no plaquette and shows that ratio exactly. A dk given by the caller is also overwritten when kmesh is given (line 441). Since bug_audit_9 #52 mesh_chern takes nk=[n1,n2], so klist.kmesh(2,nk=[n1,n2]) is the natural mesh to pass. The fix touches klist.py.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_haldane(0.15); h.add_sublattice_imbalance(0.1); h.get_chern(kmesh=klist.kmesh(2,nk=[12,8])), the same with nk=[16,6], and h.get_chern(kmesh=klist.kmesh(2,nk=[12,8]),mode="Green").

Measured: 0.95161 for [12,8] and 0.92699 for [16,6]. Green: 0.95222 with the kmesh against 1.00168 with nk=[12,8], a ratio of 0.9506.

Oracle: h.get_chern(nk=[12,8]) = 1.000000 and h.get_chern(kmesh=klist.kmesh(2,nk=12)) = 1.000000; the predicted ratio 0.009902*96 = 0.9506.

Verifier: infer_kmesh_density takes nk=round(sqrt(len(kmesh))) for both directions and infer_kmesh_dk takes one dk from it, and mesh_chern overwrites dk when kmesh is given. On a 12x8 or 16x6 mesh the result is not an integer, and the Green mode shows the density ratio alone. The agent's own Fukui-Hatsugai-Suzuki sum on the 12x8 mesh gives 1. Neither the docstring nor the guide asks for a square kmesh, and the records only use a square one. Honeycomb, has_spin=False, add_haldane(0.15), add_sublattice_imbalance(0.1). Own FHS on 12x8: 1.0000000; h.get_chern(nk=[12,8]): 1.0. h.get_chern(kmesh=klist.kmesh(2,nk=[12,8])): 0.95161, with inferred density times 96 = 0.95062 and dk=0.04976 (the mesh needs 1/24 and 1/16). nk=[16,6]: 0.92699, density ratio 0.92593. nk=[12,12]: 1.0000000. Green mode: 0.95222 with the 12x8 kmesh against 1.00168 with nk=[12,8], ratio 0.9506.

Repair proposed: In klist.infer_kmesh_density and infer_kmesh_dk, find the distinct reduced coordinates along each direction (np.unique of the rounded k1 and k2), take the two spacings s1 and s2, and use den = s1*s2 and dk = [s1/2, s2/2]. Refuse a kmesh that is not a product grid. In mesh_chern keep a dk given by the caller.

Related record: none. bug_audit_2_reproductions.md runs mesh_chern with an offset square kmesh only.

## 10. bug, wrong number: `wanniertk/wannierize.py` (Padded non-periodic directions give heavy self-neighbour b-vectors that damp the disentanglement about 30 times in 1D and 2D)

Status (`wannier-1`): confirmed by the verifier, fixed in 6bb88ed4 (see "Repairs"); the finder marked it reproduced. Area `wannier`, line 1176, `_wannierize_one_group (with _real_lattice and the engine's kmesh_get and dis_main)`.

In 1D and 2D, _real_lattice pads the non-periodic directions with vectors of length 100. kmesh_get then picks the padded reciprocal vectors as the first shells, with weight wb=1/(2|2pi/100|^2)=126.65 each. With one k-point along a padded direction, these b-vectors connect every k to itself (nnlist[k,b]=k), and _build_overlaps masks their G phase, so M(k,b) is the identity in the band basis. They add nothing to Omega or to its gradient. They do enter the Souza-Marzari-Vanderbilt Z matrix of disentangle._zmatrix as wb times the projector on the current subspace, so every update of the subspace is damped by roughly wbtot/wbtot_real. That ratio is 260.6/7.3 for graphene and 521.2/14.6 for a chain. At the default dis_num_iter=200 the disentanglement stops far from its fixed point. The engine does warn that it did not converge, and the warning asks for thousands of iterations, which is this damping and not the physics. The docstring of dis_num_iter quotes 2000 to 4800 iterations for graphene; The agent measure 4799 and 3067 as is, and 106 and 167 once the self-neighbour weight is set to zero, both converging to the same Omega_I. The weight scales with the padding length squared: padding 25 converges in 462 iterations and padding 400 gives Omega_I=0.767 at 200 iterations, so the result depends on an arbitrary internal number. On gapped groups without disentanglement the conjugate gradient reaches the same spread either way, with 20 to 40 percent more iterations as is (honeycomb 2x2 valence manifold: 37 against 27 at nk=6, 54 against 42 at nk=9).

Case: g=geometry.honeycomb_lattice(); h=g.get_hamiltonian(has_spin=False); h.get_wannier_hamiltonian(bands=[0,1], num_wann=1, dis_froz_max=-1.0, nk=8 or 12), default dis_num_iter=200. 1D: g=geometry.chain(2); h=g.get_hamiltonian(has_spin=False, tij=[1.0,0.3]); h.get_wannier_hamiltonian(bands=[0,1], num_wann=1, dis_froz_max=-1.3610, nk=12). Error measured on the lowest band along k=(x,0.37x) with 61 points (2D) or k=(x,0,0) with 81 points (1D), over the points inside the frozen window.

Measured: Graphene nk=8, default: 200 iterations, Omega_I=0.513400, largest off-mesh error inside the frozen window 9.40e-2. Graphene nk=12, default: Omega_I=0.537115, error 1.58e-2. Chain nk=12, default: Omega_I=0.559431, error 1.66e-1.

Oracle: The same call with the weight of the self-neighbour shells set to zero, and the same call as is with dis_num_iter=5000. Graphene nk=8: Omega_I=0.486154, error 1.32e-2 (106 iterations without the weight, 4799 as is). Graphene nk=12: Omega_I=0.526295, error 7.14e-3 (167 against 3067). Chain nk=12: Omega_I=0.488681, error 6.22e-2 (77 against 2846).

Verifier: After setup the b-vectors along the padded directions have weight 1/(2 (2 pi/100)^2) = 126.65 and connect every k to itself, against 7.30 (chain) and 0.68 (graphene) for the real ones. With their weight set to zero the disentanglement reaches the same Omega_I in 30 to 90 times fewer iterations, and the default of 200 iterations then converges where it now stops with the warning. The docstring of dis_num_iter records the symptom (2000 to 4800 iterations for graphene) as a property of the hard cases, not this cause, so it is not known. The engine warns and the frozen window is exact on the mesh either way, so this is slow convergence and a less accurate interpolation at the default, with a warning, more than a silent wrong number. Chain(2), has_spin=False, tij=[1.0,0.3], bands=[0,1], num_wann=1, dis_froz_max at the 60th percentile of the lower band, nk=12: wb = [126.65 x4, 7.295 x2], the four heavy ones with nnlist[k,b]=k for all k and nncell along the second and third index. As is, dis_num_iter=200: 200 iterations, Omega_I 0.559431, largest off-mesh error in the frozen window 0.166, warning. Weight zero: 77 iterations, Omega_I 0.488681, error 0.0622, no warning. As is, dis_num_iter=6000: 2846 iterations, Omega_I 0.488681, error 0.0622. Graphene, bands=[0,1], num_wann=1, dis_froz_max=-1, nk=6: wb = [126.65 x2, 0.684 x6]. As is, 200: Omega_I 0.482749, error 0.0979, warning. Weight zero: 90 iterations, 0.448608, error 0.0366. As is, 8000: still not converged by the tolerance at 8000 iterations, Omega_I 0.448608, error 0.0366. Severity by the verifier: slow convergence and an inaccurate interpolation at the default, announced by a warning; below wrong-number.

Repair proposed: After wannierpy.setup in _wannierize_one_group, set to zero the weight wb of the b-vectors along the non-periodic directions (those with nnlist[k,b]-1==k and nncell along an index >= h.dimensionality), before wannierpy.run. Their M(k,b) is the identity, so Omega, the centres and the spreads do not change, and both the Z matrix and wbtot in the line search stop seeing them. Equivalently, give kmesh_get the number of periodic directions and impose the B1 completeness relation on the periodic subspace only. The dis_num_iter docstring then needs its iteration counts redone. Verifier's note: Select the b-vectors by both conditions of the finding (nnlist[k,b]-1==k for every k, and nncell along an index >= h.dimensionality). The timing script tests only nnlist at the first k-point, which would also zero a genuine b-vector along a periodic direction with one k-point (nk=[12,1]), whose M is not the identity. The agent edited wannier_1.py in place: the label 'converged as is' now reads 'as is with dis_num_iter=5000 (a cap, not always converged)', since at the small size the current run stops at the cap and its maxdiff of 2.4e-4 compares an unconverged run. The docstring of dis_num_iter needs its iteration counts redone after the repair.

Timing script: `wannier_1.py` (checked by the verifier: true).

## 11. bug, wrong number: `wanniertk/wannierize.py` (Wannier centres along the non-periodic directions are always zero, so the returned Hamiltonian puts its orbitals at the wrong positions)

Status (`wannier-2`): confirmed by the verifier, fixed in e7e8e784 (see "Repairs"); the finder marked it reproduced. Area `wannier`, line 881, `_build_overlaps (G_mask) and get_wannier_hamiltonian (g2.r = wann_centres)`.

The centres come from the Marzari-Vanderbilt formula r_n = -(1/N) sum_kb w_b b Im ln M_nn(k,b). Along a padded non-periodic direction the only b-vectors are self-neighbours whose wrap phase is masked (G_mask), so M_nn=1 and that centre component is exactly 0 for every Wannier function, whatever the geometry. The guide defines the centre as <w_n0|r|w_n0>. get_wannier_hamiltonian then uses these centres as g2.r, so in a ribbon all Wannier orbitals collapse onto the line y=0, and in a 2D cell with z structure onto z=0. Every position-dependent quantity of the returned Hamiltonian is then wrong: a transverse electric field added with add_onsite does nothing, and a yposition or layer operator gives zero. The spreads also leave out the transverse width. The wannier_functions themselves are right, and their centroid is the oracle.

Case: 1D: g=geometry.square_ribbon(2); h=g.get_hamiltonian(has_spin=False); h.add_onsite(lambda r: 1.0 if r[1]>0 else 0.0); hw=h.get_wannier_hamiltonian(bands=[0,1], nk=8); then hE=h+0.2*y and hwE=hw+0.2*y through add_onsite(lambda r: 0.2*r[1]), bands on k=(x,0,0), 41 points. 2D: g=geometry.buckled_honeycomb_lattice(); h=g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.4); h.get_wannier_hamiltonian(bands=[0,1], nk=6) and bands=[0,0].

Measured: Ladder: wannier_centres y = [0, 0] and hw.geometry.r y = [0, 0]; bands of hw+0.2y equal the bands of h without field to 9e-16 and differ from the bands of h+0.2y by up to 0.048. Buckled honeycomb, full manifold: centre z = [0, 0]; bands=[0,0]: centre z = 0.

Oracle: Centroid sum_R sum_o |c_R[o,n]|^2 (r_o+R.a) from hw.wannier_functions: ladder y = -0.5 and +0.5 (the two orbitals, as the full manifold must give); buckled honeycomb full manifold z = +0.1667 and -0.1667 (the orbital positions); bands=[0,0]: z = -0.0515. The in-plane components agree with the centroid (-0.2357,0.4082 against -0.2363,0.4092).

Verifier: The centres come from the b-vector formula only, and along a padded direction the only b-vectors are self-neighbours with M=1 (G_mask), so that component is zero; get_wannier_hamiltonian writes them to g2.r. On the full manifold of a two-leg ladder the Wannier functions are the two orbitals exactly (spread 8e-13), so the centres must be y=-0.5 and +0.5, and they come out 0 and 0. A transverse field added to the returned Hamiltonian then does nothing, and with the orbital y put by hand it reproduces the bands of h with the field to 1e-15. The docstring and the guide call them centres (Cartesian) with no word on the non-periodic directions, and no record covers it. geometry.square_ribbon(2), has_spin=False, onsite 1.0 on the leg with y>0, bands=[0,1], nk=8: orbital r = (0,-0.5,0), (0,0.5,0); wannier_centres = hw.geometry.r = (0,0,0), (0,0,0); each Wannier function has weight 1.0 on one orbital of the home cell and 0 elsewhere. Bands on 41 k: |hw - h| = 9e-16; with add_onsite(0.2*y) on both, |hw - h| = 0.0482, and hw with the field equals h without it to 9e-16; with y of the orbitals written into hw.geometry.r by hand, 1e-15. Buckled honeycomb, add_sublattice_imbalance(0.4), bands=[0,1], nk=6: orbital z = +0.1667, -0.1667; centre z = 0, 0.

Repair proposed: For the components along non-periodic directions, take the centre from the Wannier functions, sum_R sum_o |c_R[o,n]|^2 r_o, which is exact there since that position is not periodic, and use the same functions for the transverse second moment if the spreads are meant to include it. Write these centres into wannier_centres and g2.r.

## 12. bug, wrong number: `dos.py` (surface_dos default k-list counts the zone boundary k=-0.5 and k=0.5 twice)

Status (`kpm-dos-ldos-6`): confirmed by the verifier, fixed in 92c23c9c (see "Repairs"); the finder marked it reproduced. Area `kpm-dos-ldos`, line 690, `surface_dos`.

The default klist of dos.surface_dos, used for a 2D Hamiltonian, is [[k,0,0] for k in np.linspace(-.5,.5,50)]. It includes both endpoints, which are the same k-point, so k=0.5 gets double weight and the average is divided by 50 instead of 49. This gives a bias of order 1/nk with a definite sign, not a convergence error. It is large when the surface weight sits near the zone boundary. Its three siblings (dos1d_ewindow, dos2d_ewindow, surface2bulk) were made periodic in ce028966 for the same defect, and surface_dos was left out. heterostructure.surface_dos (transporttk/sdos.py) also reaches it for 2D leads.

Case: g = geometry.square_lattice(); h = g.get_hamiltonian(has_spin=False); dos.surface_dos(h, energies=[E], delta=0.05) with the default klist, at E = 0.4, -3.5 and -3.8. Oracle: the same call with klist=[[k,0,0] for k in np.linspace(-.5,.5,200,endpoint=False)], and with the 49-point periodic mesh np.linspace(-.5,.5,50)[:-1].

Measured: E=0.4: default 0.60012, converged periodic mean 0.61216 (-2.0%). E=-3.5: default 0.13397, converged 0.12372 (+8.3%). E=-3.8: default 0.06365, converged 0.05645 (+12.8%). The 49-point periodic mesh agrees with the converged value to 0.03%. The default equals exactly the mean over linspace(-.5,.5,50) with both ends.

Oracle: The Brillouin-zone average on a periodic mesh (endpoint=False), converged at 200 points.

Verifier: dos.surface_dos builds its default klist with np.linspace(-.5,.5,50), both ends included, and divides by len(klist). The two ends are the same k-point. The siblings repaired in ce028966 use endpoint=False and surface_dos was not in that commit. The guide documents only the missing 1/pi of this family as a convention, not the mesh. No record names this defect. Spinless square lattice, delta=0.05. The agent's oracle is analytic: the surface Green's function of a semi-infinite chain with onsite 2cos(2 pi k) and hopping 1, g=(z-sqrt(z^2-4))/2, and -Im g with no 1/pi. Per k-point the code agrees with it (k=0.13: 0.85023178 against 0.85023178). E=0.4: default 0.600118, analytic mean over the 50 points with both ends 0.600118, analytic periodic mean over 49 points 0.611954, converged (20000 points) 0.612162, so the default is 2.0% low. E=-3.5: default 0.133966, converged 0.123719, 8.3% high. E=-3.8: default 0.063648, converged 0.056446, 12.8% high.

Repair proposed: Use klist = [[k,0.,0.] for k in np.linspace(-.5,.5,50,endpoint=False)], as ce028966 did for the siblings.

Related record: none for surface_dos; bug_audit_9.md, closing section (ce028966), fixed the same defect in dos1d_ewindow, dos2d_ewindow and surface2bulk only

## 13. bug, wrong number: `embeddingtk/embedded.py` (The embedded density matrix drops every state below emin=-10)

Status (`green-embedding-transport-1`): confirmed by the verifier, fixed in bd63b0ed (see "Repairs"); the finder marked it reproduced. Area `green-embedding-transport`, line 114, `get_dm`.

get_dm integrates the contour from a fixed emin=-10 to the Fermi energy. Nothing checks that the spectrum of the embedded system lies above emin. A level or a band below -10 is left out of the density matrix without a warning, and the vertical end at emin then cuts through the band. Embedding.get_density_matrix, Embedded_Hamiltonian.get_density_matrix and every embedded mean-field loop call it with this default. A deep impurity level or a band wider than 20 is a valid input.

Case: (a) h = geometry.chain().get_hamiltonian(has_spin=False, tij=[6.0]), a band from -12 to 12; eb = embedding.Embedding(h); eb.get_density_matrix(). (b) h = geometry.chain().get_hamiltonian(has_spin=False); hm = h.copy(); hm.add_onsite(-15.); eb = embedding.Embedding(h, m=hm); eb.get_density_matrix()[0,0].

Measured: (a) 0.313569 against 0.5, the exact half filling. 1/2 - arccos(10/12)/pi = 0.3135705 is the weight of the band in [-10,0], so the states between -12 and -10 are the ones missing. With emin=-20 the same call gives 0.500001. (b) 0.004384 against 0.995616 for a finite chain of 601 sites with the same defect (exact diagonalization, occupied states below zero), and 0.995614 with emin=-25.

Oracle: Exact half filling of the pristine chain and the analytic weight of the band in [-10,0]; exact diagonalization of a 601-site chain with the defect.

Verifier: get_dm integrates from the fixed emin=-10 and nothing compares it with the bottom of the spectrum. The docstring names emin as the start of the contour and gives no warning. bug_audit_5.md finding 7 treats emin only as a source of quadrature noise. (a) Spinless chain with hopping 6, band from -12 to 12: Embedding(h).get_density_matrix() gives 0.313569. The exact half filling is 0.5, and the analytic weight of the band in [-10,0] is 1/2 - arccos(10/12)/pi = 0.313571. With emin=-20 the call gives 0.500001. (b) Chain with hopping 1 and an onsite -15 on the defect: default 0.004384. The agent's oracle is analytic: bound state at -sqrt(229) = -15.1327 with weight 15/sqrt(229) = 0.991228 on the site, plus the continuum part below zero from the exact local Green's function, 0.004386, total 0.995614. So the default returns only the continuum part. With emin=-25 the call gives 0.995614.

Repair proposed: Take emin from a lower bound of the spectrum of the embedded system, with emin=None as the default: for instance the Gershgorin bound of the defect matrix m and of the Bloch hoppings of H, min_i [Re m_ii - sum_{j!=i} |m_ij| - sum_d sum_j |t_d,ij|], minus a margin, and for a boundary or an embedded selfenergy the bound of its Hermitian part added. An explicit emin above that bound can raise. A larger constant is not the fix. Verifier's note: A bound from the spectrum is the right repair. A refusal when emin is above the Gershgorin bound follows the rule of refusing bad cases.

Related record: bug_audit_5.md finding 7 mentions the hardcoded emin=-10 only as a source of quadrature noise. The states lost below emin are not recorded.

## 14. bug, wrong number: `transporttk/builder.py` (A junction with a p-wave lead on the left takes that lead as the normal one)

Status (`green-embedding-transport-2`): confirmed by the verifier, fixed in 62de7312 (see "Repairs"); the finder marked it reproduced. Area `green-embedding-transport`, line 148, `get_reflection_normal_lead`.

get_reflection_normal_lead decides which lead is normal from the electron-hole block of left_intra alone. A superconductor whose pairing lives on the bonds (px, any p-wave, d-wave or extended pairing) has no onsite pairing, so when it is the left lead it is taken as normal. didv_BdG then computes the BTK conductance from the reflection of the superconducting lead. With the same leads in the other order the result is right. didv._lead_is_superconducting, which reads every hopping through get_anomalous_hamiltonian, does say that the left lead is superconducting. The absolute threshold of 1e-4 on the sum of the onsite pairing also takes a weak s-wave lead as normal.

Case: hn = geometry.chain().get_hamiltonian(has_spin=True); hn.add_onsite(0.3); hp = hn.copy(); hp.add_pairing(delta=0.2, mode="px"); hn2 = hn.copy(); hn2.setup_nambu_spinor(); heterostructures.build(hp, hn2).didv(energy=E) against heterostructures.build(hn2, hp).didv(energy=E), for E = 0.05 and 0.12.

Measured: build(hp, hn2) gives 6.6e-12 at E=0.05 and 7.0e-12 at E=0.12. build(hn2, hp) gives 3.999993 and 3.999960. The BTK sum of the same S-matrix with the right lead taken as normal gives 3.999993 at E=0.05. At E=0 the wrong path gives 3.99990, right by accident. get_reflection_normal_lead returns s[0][0] for build(hp, hn2). An s-wave control, add_swave(0.2), gives 3.958581 in both orders.

Oracle: Mirror symmetry of the two-terminal junction, and the BTK sum of the same S-matrix with the normal lead chosen right.

Verifier: get_reflection_normal_lead tests only the onsite electron-hole block of left_intra. A px lead has its pairing in left_inter, so it is taken as the normal lead. The guide says at most one lead can be superconducting and does not ask for the normal lead on a given side. No record covers the choice. Spinful chain, onsite 0.3, px pairing 0.2 (gap of the lead 0.395 from the Bloch spectrum). build(P,N).didv gives 6.6e-12 at E=0.05 and 7.0e-12 at E=0.12. build(N,P).didv gives 3.999993 and 3.999960. The agent's oracle is the BTK limit of a transparent contact inside the gap, 2 per channel, so 4. The onsite electron-hole block of the px lead sums to 0.0 and that of left_inter to 0.4. didv._lead_is_superconducting gives True for the px lead and False for the normal one. An s-wave control (0.2) gives 3.958552 in both orders.

Repair proposed: Decide the normal lead with didv._lead_is_superconducting(ht.Hl) and didv._lead_is_superconducting(ht.Hr), which read the inter-cell pairing too. Where Hl and Hr are missing, test the electron-hole blocks of both left_intra and left_inter (and of the right lead), with a threshold relative to the size of the lead matrices. Verifier's note: The suggested fix is right. A weak s-wave lead (pairing 2e-5) next to an s-wave lead of 0.2 is taken as normal and returns 3.948 with no error, the absolute threshold. The remark of the finder on E=0 was not rerun.

Related record: none. bug_audit_10.md finding 7 changed btk_probabilities, which reads this choice, and not the choice itself.

## 15. bug, wrong number: `transporttk/dos.py` (The junction DOS and dos_impurity are pi times the DOS of the rest of the package)

Status (`green-embedding-transport-3`): confirmed by the verifier, fixed in efd59d07 (see "Repairs"); the finder marked it reproduced. Area `green-embedding-transport`, line 66, `device_dos (and embedding.dos_impurity, src/pyqula/embedding.py lines 216-217)`.

device_dos returns -Im Tr G without the 1/pi, so Heterostructure.get_dos, get_coupled_central_dos, get_coupled_left_dos, get_coupled_right_dos and the junction kdos are pi times the density of states. The LDOS of the same junction, Heterostructure.get_ldos, divides by pi, so the sum of the LDOS of a cell is the DOS of that cell over pi. embedding.dos_impurity returns -Im Tr G for the pristine and for the defective cell, while Embedding.get_dos and Embedding.multidos sum the LDOS, which has the 1/pi. So two routines of one object differ by exactly pi. bug_audit_2.md made -Im Tr G/pi the DOS of h.get_dos and of the LDOS routes, and dos.py divides the raw trace of green.green_operator by pi; these two routes were left out of that sweep.

Case: g = geometry.chain().get_supercell(2); h = g.get_hamiltonian(has_spin=False); ht = heterostructures.build(h, h, central=[h, h]); ht.get_coupled_central_dos(energy=0.4) against the sum over the two sites of cell 0 of ht.get_ldos(energy=0.4, write=False). embedding.dos_impurity(h, energies=[0.4], write=False) against embedding.Embedding(h).get_dos(energy=0.4, write=False).

Measured: Junction DOS 1.020621 against the LDOS sum 0.324874, a ratio of 3.14159265. dos_impurity 1.020606 against Embedding.get_dos 0.324869. The analytic DOS of the chain, two sites times 1/(pi sqrt(4 - E^2)), is 0.324874 at E=0.4.

Oracle: Analytic DOS of the chain, and the LDOS of the same junction and of the same embedding.

Verifier: device_dos and dos_impurity return -Im Tr G with no 1/pi. Their docstrings say density of states and state no convention. The guide documents the missing 1/pi only for the surface family (surface kdos and dos.surface_dos). Heterostructure.get_ldos and Embedding.get_dos of the same objects divide by pi. 2-site cell of the spinless chain, E=0.4. Analytic DOS of the cell 2/(pi sqrt(4-E^2)) = 0.324874. ht.get_coupled_central_dos gives 1.020621 and ht.get_dos gives 1.020621, a ratio 3.141593 to the analytic value. The LDOS of the junction is 0.162437 per site, 0.324874 per cell. embedding.dos_impurity gives 1.02061 for the pristine and the defective cell, and Embedding.get_dos gives 0.324869.

Repair proposed: Divide by pi in device_dos, which covers get_dos, the coupled DOS and kdos of a junction, and in dos_impurity, as the sweep of bug_audit_2.md did for h.get_dos. Verifier's note: This is a decision of the maintainer. For the surface family the missing 1/pi was documented and kept. For spin_splitting_density the decision of 2026-09-24 was to divide (audit_open_decisions.md 2.1). Dividing moves every junction DOS, junction kdos and dos_impurity value by pi.

Related record: none. bug_audit_2.md swept the 1/pi of h.get_dos and of the LDOS routes and does not list these two.

## 16. bug, wrong number: `operators.py` (The layer operator and a function-of-position operator are -1 on the holes of a Nambu Hamiltonian)

Status (`operators-spectra-1`): confirmed by the verifier, fixed in 0902b6a7 (see "Repairs"); the finder marked it reproduced. Area `operators-spectra`, line 743, `get_layer, and the callable branch of operatortk/registry.py get_operator (line 148)`.

get_layer builds its diagonal with h.spinless2full. For a Nambu Hamiltonian that is the Nambu lift of an onsite energy, +1 on the electron and -1 on the hole components. Unlike get_bulk and index, it does not square the matrix. The callable and Potential branch of registry.get_operator builds the operator as an onsite energy, with add_onsite on a copy of h, so it has the same lift. As the weight of a state the operator then gives sum_i f_i (|u_i|^2 - |v_i|^2) instead of sum_i f_i (|u_i|^2 + |v_i|^2). This enters the bands, the kdos, the DOS and the Fermi surface with operator=, and the projected DOS can be negative. The vev is right by reading, since vev_operator drops the hole-hole block. The site operator had the same defect and was repaired on 6 December 2026, with +1 on the four Nambu components. The operators sublatticeA/B, x/y/zposition, bulk and location are already +1 on the holes, so h.get_operator(lambda r: r[1]) and h.get_operator("yposition") disagree on a Nambu Hamiltonian. operators.rfunction2operator and operators.density2operator have the same defect, and no caller.

Case: g = specialgeometry.multilayer_graphene(l=[0,0]) (two decoupled honeycomb layers, dz=3); h = g.get_hamiltonian(has_spin=True); h.add_onsite(0.4); h.add_swave(0.2); P0 = h.get_operator("layer",n=0); P1 = h.get_operator("layer",n=1); Pf = h.get_operator(lambda r: 1.0 if abs(r[2]-max(g.z))<1e-3 else 0.0); h.get_bands(kpath=[[0.13,0.31,0.]],operator=[P0,P1,Pf,"sublatticeA","sublatticeB"],write=False); h.get_kdos_bands(kpath=[[0.13,0.31,0.]],energies=np.linspace(-2,2,5),delta=0.1,operator=P0, then P1, then None, write=False)

Measured: The diagonal of P0 on the first two sites is [1,1,-1,-1,1,1,-1,-1], and the diagonal of Pf on a top-layer site is the same. The weights of P0 and of Pf range from -0.993 to 0.993. max|w(P0)+w(P1)-1| = 1.993. The kdos summed over the two layers at E=-2,-1,0,1,2 is [-1.558, 9.946, 0.000, -9.946, 1.558].

Oracle: The projectors on the two layers add to the identity, so their weights add to 1 for every state and their kdos add to the total kdos, [1.815, 10.695, 0.361, 10.695, 1.815]. The pair sublatticeA and sublatticeB, built with +1 on the holes, adds to 1 within 1.6e-15.

Verifier: get_layer returns self.spinless2full(m), the Nambu lift of an onsite energy, and the callable branch of registry.get_operator builds the operator with add_onsite on a copy. Both are -1 on the holes. The repair of 6 December 2026 (bugs_from_quantum_lattice.md item 6) covered the site operator only, and sublattice and position operators use _site_diagonal with +1 on the holes. Two decoupled honeycomb layers (multilayer_graphene(l=[0,0])), spinful, onsite 0.4, s-wave 0.2. Diagonal of the layer operator on its sites: [1,1,-1,-1] per site, and the same for a callable that is 1 on the top layer. The callable lambda r: r[2] gives [-1.5,-1.5,1.5,1.5] on a site where "zposition" gives -1.5 four times. At k=[0.13,0.31,0] its own weights on layer 0, summed over the four Nambu components of the eigenvectors, are 0 or 1 for every state. get_bands gives weights between -0.9934 and 0.9934, with max|w0+w1-1| = 1.993, while sublatticeA plus sublatticeB is 1 to 1.6e-15. The DOS (nk=10, delta=0.1) projected on layer 0 plus layer 1 is [-1.458,-1.144,0.366,1.206,0,...] against the total [3.170,3.440,2.608,1.845,0.803,...], so it is negative. The vev is right: 0.94063 on each site of the layer for both layer operators, equal to the density.

Repair proposed: Build these projectors with +1 on every Nambu component, as get_site and _site_diagonal do. get_layer becomes _site_diagonal(h, bool_layer_array(h.geometry,n)). The callable branch of registry.get_operator evaluates the function on the positions and returns _site_diagonal(h,[f(r) for r in h.geometry.r]), as get_rop does, instead of add_onsite on a copy. Do the same for rfunction2operator and density2operator, or remove them as dead code. The vev does not change, since vev_operator drops the hole-hole block. Verifier's note: The suggested fix is right. The callable branch then no longer is an onsite energy on a Nambu Hamiltonian, which is the same choice the maintainer made for the site operator.

Related record: none. Item 6 of bugs_from_quantum_lattice.md (item 29 of open_items.md, closed) repaired the same defect for the site operator only.

## 17. bug, wrong number: `spectrum.py` (total_energy(mode="integrate") is 2^d times the mesh energy in 2D and raises in 1D)

Status (`operators-spectra-2`): confirmed by the verifier, fixed in 8ed89b57 (see "Repairs"); the finder marked it reproduced. Area `operators-spectra`, line 335, `total_energy`.

mode="integrate" integrates the energy per kpoint over k in [-1,1] in 1D and [-1,1]^2 in 2D. That is two Brillouin zones per direction, and the result is never divided by the volume 2^d of the domain. The mesh and random modes return the mean over one Brillouin zone. In 2D the result is 4 times the mesh value. In 1D quad hands enek a float, which reaches the Bloch generator as a 0-d array and raises IndexError. So the factor of 2 in 1D is seen by reading only. The same function also accepts kp= and overwrites it in every mode, and response.energy_qvector_generator passes it.

Case: g = geometry.square_lattice(); h = g.get_hamiltonian(); h.add_onsite(0.3); h.get_total_energy(nk=100,mode="mesh"); h.get_total_energy(mode="integrate",tol=1e-4). Then g = geometry.chain(); h = g.get_hamiltonian(); h.get_total_energy(nk=400); h.get_total_energy(mode="integrate",tol=1e-6).

Measured: Square lattice: mesh -1.34615, integrate -5.38284, a ratio of 3.9987. Chain: integrate raises IndexError (too many indices for array: array is 0-dimensional, but 1 were indexed), and the mesh gives -1.27321.

Oracle: The mesh mode, the mean over the Brillouin zone. For the chain it agrees with the analytic -4/pi = -1.27324 within 3e-5.

Verifier: mode="integrate" integrates enek over [-1,1] in 1D and [-1,1]^2 in 2D and does not divide by the size of the domain. In 1D quad passes a float as the k-point. No test and no example uses this mode, and internal_consistency.md only lists it. Spinful square lattice, onsite 0.3: mesh (nk=100) -1.346155, integrate (tol=1e-3) -5.382902. The agent's oracle, 2 times the mean of min(e,0) with e = 0.3+2cos+2cos on a 600x600 midpoint mesh, is -1.346113, so the ratio is 3.9988. Chain: mesh (nk=400) -1.273213 against the analytic -4/pi = -1.273240, and integrate raises IndexError (too many indices for array: array is 0-dimensional, but 1 were indexed). The factor 2 in 1D and the unused kp= are by reading only.

Repair proposed: Integrate over one Brillouin zone, [0,1] and [0,1]^2, or divide by 2^d. Pass the kpoint as [k,0.,0.] in 1D and [x,y,0.] in 2D. Drop kp=, or use it as the list of kpoints of the random mode. Verifier's note: The suggested fix is right.

Related record: none (internal_consistency.md lists the three modes but not this defect)

## 18. bug, wrong number: `geometrytk/lattices.py` (square_lattice_bipartite has a sublattice that is not bipartite: a stripe, not a Neel pattern)

Status (`geometry-builders-1`): confirmed by the verifier, fixed in ef977725 (see "Repairs"); the finder marked it reproduced. Area `geometry-builders`, line 424.

square_lattice_bipartite puts its four sites at (-0.5,-0.5), (0.5,-0.5), (0.5,0.5), (-0.5,0.5) and sets sublattice=[-1,1,1,-1]. The sites 1 and 2 are first neighbors and both have +1, and the sites 0 and 3 are first neighbors and both have -1. So the sign depends only on x, which is a stripe. Every routine that reads g.sublattice then gets the stripe instead of the two sublattices of the square lattice: add_sublattice_imbalance gives a stripe potential and no staggered gap, add_antiferromagnetism and the mean-field guess mf="antiferro" seed a stripe magnet instead of the Neel state, and the sublattice operator is wrong. bisquare_ribbon is built from this cell and inherits it, and examples/readme_examples/rpa_square_af uses bisquare_ribbon with mf="antiferro". The geometry itself is right: g.get_sublattice() on the same positions gives the correct coloring.

Case: g = geometry.square_lattice_bipartite(); h = g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.3); bands on a 10x10 k-mesh, gap between band 2 and band 3. Also the largest s_i*s_j over all first-neighbor bonds, images included. Oracle: g2 = geometry.square_lattice().get_supercell(2); g2.get_sublattice(); the same add_sublattice_imbalance(0.3).

Measured: Largest s_i*s_j over the bonds is +1 (it must be -1); the same for bisquare_ribbon(2). Gap with add_sublattice_imbalance(0.3): 0.0447 on the 10x10 mesh, against 0.6 for the oracle cell with the recomputed sublattice. add_antiferromagnetism(0.5) gives the onsite spin splitting -,+,+,- on the four sites, against the Neel pattern +,-,+,-.

Oracle: A staggered potential m on a bipartite square lattice opens a gap 2m=0.6 at half filling; get_sublattice() on the same cell gives [1,-1,-1,1] with every bond joining opposite signs.

Verifier: The sublattice [-1,1,1,-1] of square_lattice_bipartite depends only on x, so it is a stripe pattern and not a bipartite one. add_sublattice_imbalance and add_antiferromagnetism follow the stripe, and bisquare_ribbon inherits it. Nothing in tests or the records treats this as a convention. g = geometry.square_lattice_bipartite(). The agent checked the first-neighbor bonds myself, with the images included, and the largest s_i*s_j is +1 where a bipartite cell gives -1. h = g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.3): the gap between band 2 and band 3 on a 12x12 mesh is 0.0447. The oracle cell, square_lattice().get_supercell(2) with get_sublattice() = [1,-1,-1,1], gives 0.600, which is 2m. bisquare_ribbon(2) has the sublattice [-1,1,1,-1,-1,1,1,-1]. add_antiferromagnetism(0.5) on the spinful cell gives the onsite sz splittings -1,+1,+1,-1 on the four sites, and the Neel pattern alternates around the plaquette.

Repair proposed: Set g.sublattice = [1,-1,1,-1] (alternating around the plaquette), or call g.get_sublattice() in the factory. Then bisquare_ribbon is right too. The handedness test lists this factory, so only the sublattice changes.

## 19. bug, wrong number: `neighbor.py` (A sparse Hamiltonian from a hopping function drops every hopping with |t| <= 1e-3; the dense one keeps it)

Status (`geometry-builders-2`): confirmed by the verifier, fixed in d3030fc7 (see "Repairs"); the finder marked it reproduced. Area `geometry-builders`, line 157.

neighbor.parametric_hopping, the builder behind g.get_hamiltonian(tij=function) in the multicell branch, keeps a hopping in its sparse branch only if abs(val) > minimum_hopping = 1e-3, an absolute threshold. The dense branch keeps every value. So the same function gives two different Hamiltonians depending on is_sparse, and a sparse Hamiltonian is chosen by default when the cell has more orbitals than limits.densedimension. A weak second-neighbor hopping, a weak interlayer tail or a small perturbation written as a function disappears without a warning. This is the same class of absolute threshold that bug_audit_8.md recorded and repaired in _has_entries, but this second one in parametric_hopping was left. By reading, the same builder is behind distance_cut_interaction (_interaction_matrices calls get_hamiltonian(tij=Vr) with is_sparse=None), so a Vr entry below 1e-3 on a cell of more than 10000 sites is also dropped.

Case: g = geometry.honeycomb_lattice(); f(r1,r2) = 1 at distance 1, 5e-4 at distance sqrt(3), 0 otherwise; h = g.get_hamiltonian(tij=f,has_spin=False,is_sparse=s) for s=False and s=True; eigenvalues of H(k) at Gamma and at K=(1/3,1/3). Oracle: the dense build, and g.get_hamiltonian(tij=[1.0,5e-4],has_spin=False,is_sparse=True), the list path.

Measured: Sparse function build: E(Gamma) = [-3.0, 3.0], E(K) = [0, 0]. Dense function build: E(Gamma) = [-2.997, 3.003], E(K) = [-0.0015, -0.0015]. The sparse list build gives [-2.997, 3.003] like the dense one.

Oracle: The second-neighbor hopping t2 shifts both levels by 6 t2 = 0.003 at Gamma and by -3 t2 = -0.0015 at K; the dense function build and the list build show it.

Verifier: neighbor.parametric_hopping keeps a value in its sparse branch only if abs(val) > minimum_hopping = 1e-3, while the dense branch keeps every value. So the same function gives two Hamiltonians depending on is_sparse. bug_audit_8.md records only the threshold of _has_entries in multicell.py. honeycomb_lattice(), f = 1 at distance 1, 5e-4 at sqrt(3), 0 otherwise. is_sparse=False gives E(Gamma) = [-2.997, 3.003] and E(K=(1/3,1/3)) = [-0.0015, -0.0015]. is_sparse=True gives [-3, 3] and [0, 0]. The analytic shift of t2=5e-4 is 6*t2 = 0.003 at Gamma and -3*t2 = -0.0015 at K, which the dense build shows and the sparse build loses.

Repair proposed: Keep every value that is not exactly zero in the sparse branch (val != 0), as the dense branch and _has_entries do. The cut on distance is already done by g2h.cut_pairs, so no threshold on the value is needed.

Related record: bug_audit_8.md records the absolute threshold of _has_entries in multicell.py (repaired); this threshold in neighbor.parametric_hopping is not recorded

## 20. bug, wrong number: `specialhopping.py` (phase_C3 multiplies by t only three of the six bond directions, so valence_TMDC(t=...) has a wrong bandwidth)

Status (`geometry-builders-3`): confirmed by the verifier, fixed in 0028e83d (see "Repairs"); the finder marked it reproduced. Area `geometry-builders`, line 129.

phase_C3(g,phi,t) returns t*exp(i phi pi) when the bond is along one of three directions 120 degrees apart, and in the for-else branch it returns exp(-i phi pi) without t for the three opposite directions. With t=1 (the default) the hopping is Hermitian, but with any other t the bond and its reverse have different magnitudes. The Hermitian builder evaluates one direction of each bond and takes its adjoint, so the stored hopping is t on some bond directions and 1 on others, depending on which cell is forward. valence_TMDC and SOC_TMDC pass their keywords to phase_C3, so valence_TMDC(t=2) is affected. It is not fully silent: get_hamiltonian warns that the function is not reciprocal.

Case: h = specialhamiltonian.valence_TMDC(soc=0.0,t=t) for t=1 and t=2; bandwidth over a 12x12 k-mesh; the stored hopping matrices of the six neighbor cells.

Measured: t=1: bandwidth 9.0, all six neighbor hoppings 1. t=2: bandwidth 16.0, hoppings 2 on the cells (1,0), (0,1) and their reverses, but 1 on (1,1) and (-1,-1). A non-reciprocity warning is raised.

Oracle: Scaling every hopping by t scales the band structure by t: bandwidth 2 x 9 = 18, and all six hoppings of magnitude 2.

Verifier: phase_C3 multiplies by t only the three directions of zs. The else branch returns exp(-i phi pi) without t, so for t != 1 a bond and its reverse differ in magnitude. specialhamiltonian.valence_TMDC(soc=0.0,t=t) on a 12x12 k-mesh. t=1 gives a bandwidth of 9.0 and all six neighbor hoppings of magnitude 1, with no warning. t=2 gives a bandwidth of 16.0, against 18 from scaling by t. Its hoppings have magnitude 2 on (1,0), (0,1) and their reverses but 1 on (1,1) and (-1,-1), and one non-reciprocity warning is raised.

Repair proposed: Return t*np.exp(-1j*phi*np.pi) in the else branch, so a bond and its reverse are conjugate for any real t.

Related record: none (bug_audit_2.md treats SOC_TMDC ignoring soc, a different defect)

## 21. bug, wrong number: `geometrytk/lattices.py` (square_zigzag_ribbon never sets its lattice vector, so the ribbon is a set of isolated cells with flat bands)

Status (`geometry-builders-4`): confirmed by the verifier, fixed in 90da77d5 (see "Repairs"); the finder marked it reproduced. Area `geometry-builders`, line 173.

square_zigzag_ribbon sets g.celldis = sqrt(2) but not g.a1, so a1 stays at the default [100,0,0] of Geometry. The Hamiltonian then has no hopping between cells: the ribbon is a finite cluster repeated every 100 length units, its bands do not depend on k, and the end sites have one neighbor where they should have three. Nothing in the repository calls it, but it is a public factory.

Case: g = geometry.square_zigzag_ribbon(2); h = g.get_hamiltonian(has_spin=False); eigenvalues of H(k) at k=0, 0.25, 0.5. Oracle: the same geometry with g.a1 = [sqrt(2),0,0] set by hand.

Measured: a1 = [100,0,0]; coordination [1,2,2,1]; eigenvalues [-1.618,-0.618,0.618,1.618] at every k.

Oracle: With a1 = (sqrt(2),0,0) the eigenvalues are [-3.236,-1.236,1.236,3.236] at k=0, [-2.288,-0.874,0.874,2.288] at k=0.25 and 0 at k=0.5, the dispersive bands of a (11) ribbon of the square lattice.

Verifier: square_zigzag_ribbon sets celldis but never a1, so a1 stays at the default [100,0,0] and the cells do not couple. g = geometry.square_zigzag_ribbon(2): a1 = [100,0,0], and H(k) gives [-1.618,-0.618,0.618,1.618] at k = 0, 0.25 and 0.5. Oracle, the same geometry with a1 = (sqrt2,0,0) set by hand: [-3.236,-1.236,1.236,3.236] at k=0, [-2.288,-0.874,0.874,2.288] at k=0.25 and 0 at k=0.5.

Repair proposed: Add g.a1 = np.array([s2,0.,0.]) next to g.celldis, and call g.get_fractional() as the other ribbons do.

## 22. bug, wrong number: `gap.py` (get_gap on a sparse Hamiltonian returns a fraction of the gap)

Status (`leaves-3`): confirmed by the verifier, fixed in 89c49986 and 1ae0c1b8 (see "Repairs"); the finder marked it reproduced. Area `leaves`, line 156, `optimize_energy (h.get_gap)`.

On a sparse h, optimize_energy diagonalizes each H(k) with algebra.smalleig(hk,numw=3), the three eigenvalues nearest zero. At a k where all three sit on one side of zero, func or funv finds no state on the other side, and the bare except returns 0.0. The optimizer takes that 0.0 as the band edge, so the gap loses the conduction or the valence part. optimize_energy turns h sparse by itself when h.intra.shape[0] > 2000, so every large supercell of an insulator whose Fermi level is not in the middle of the gap is affected. A metal is not affected: dense and sparse both give 0.

Case: g = geometry.honeycomb_lattice().get_supercell(3); h = g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); h.add_onsite(0.3); hs = h.copy(); hs.turn_sparse(); h.get_gap(), hs.get_gap(), h.get_gap(mode="conduction"), hs.get_gap(mode="conduction")

Measured: sparse get_gap 0.2, sparse conduction edge 0.0. At k=(1/3,1/3) smalleig(numw=3) gives -0.7116 three times, so no positive state is seen there.

Oracle: Analytic gap 1.0: the bands are 0.3 +- sqrt(0.25+|f(k)|^2), valence top -0.2, conduction bottom 0.8. The dense path gives 1.0 and 0.8.

Verifier: On a sparse h, optimize_energy takes smalleig(hk,numw=3). Where all three levels are on one side of zero, the bare except turns the empty set into 0.0, which the optimizer then takes as a band edge. honeycomb_lattice().get_supercell(3), spinless, add_sublattice_imbalance(0.5), add_onsite(0.3). Dense eigenvalues on a 31x31 mesh, its oracle: valence top -0.200, conduction bottom 0.800, gap 1.000. Dense get_gap gives 1.0 and conduction 0.8. After turn_sparse, get_gap gives 0.200 and conduction 0.0. smalleig(numw=3) at k=(1/3,1/3) gives -0.71159 three times.

Repair proposed: On the sparse path take the highest state below zero and the lowest state above zero directly, algebra.partial_eigh(hk,1,sigma=0.,which="below") and which="above" with return_eigenvectors=False, and do not turn an empty set into 0.0.

Related record: none (bug_audit_2.md lists only the dead helpers gap2d, raw_gap, gap_line as unbatched)

## 23. bug, wrong number: `qpitk/fourier.py` (QPI q-mesh and commensurate potential read stale reciprocal vectors g.b1, g.b2)

Status (`leaves-4`): confirmed by the verifier, fixed in 42fb9288 and 8f0ab19d (see "Repairs"); the finder marked it reproduced. Area `leaves`, line 60, `commensurate_qmesh (get_qpi_impurity); also potentials.commensurate_potential at potentials.py:96`.

commensurate_qmesh builds the q-mesh of get_qpi_impurity from g.b1 and g.b2, and potentials.commensurate_potential builds its wave vector from k*g.b1. These attributes are only refreshed by g.update_reciprocal() or g.get_fractional(). lieb_lattice and honeycomb_lattice_zigzag never call either and keep the default b1=[1,0,0], b2=[0,1,0]. rectangular_kagome_lattice keeps the b1 of the hexagonal kagome cell it starts from. Supercells and the other common lattices are fine, since they call get_fractional. On the Lieb lattice the mesh spans two zones at half the resolution and contains the Bragg point 2 pi b1. On the zigzag honeycomb cell the q are incommensurate with the supercell, which gives the finite-size leakage the docstring warns about. On the rectangular kagome cell the mesh is skewed (a2.b1 = -0.5 instead of 0). commensurate_potential on the Lieb lattice gives a potential constant on the sites, and enforce_amplitude divides by zero, so every onsite value is NaN.

Case: For name in lieb_lattice, honeycomb_lattice_zigzag, rectangular_kagome_lattice: g0 = getattr(geometry,name)(); r = g0.get_hamiltonian(has_spin=False).get_supercell((4,4,1)).geometry.r; q = qpitk.fourier.commensurate_qmesh(g0,4); ft = abs(ldos_fourier_transform(r,ones,q)). Also potentials.commensurate_potential(geometry.lieb_lattice()) evaluated on the three sites.

Measured: Lieb: g.b1=[1,0,0], g.b2=[0,1,0]; the uniform LDOS has |FT| at a q != 0 of the mesh equal to 0.333 of |FT(0)|. Zigzag honeycomb: g.b1=[1,0,0], g.b2=[0,1,0]; leakage 0.148. Rectangular kagome: g.b1=[0.25,-0.144,0]. commensurate_potential on Lieb: [nan, nan, nan].

Oracle: a_i.b_j = delta_ij (qpitk.tmatrix.reciprocal_vectors): Lieb [[0.5,0],[0,0.5]], zigzag [[0.577,0],[0,0.333]], rectangular kagome [[0.25,0],[0,0.289]]. With these the leakage is 0 to 1e-12, and after g.update_reciprocal() the Lieb potential is [0.333,-0.667,0.333].

Verifier: commensurate_qmesh and commensurate_potential read g.b1 and g.b2, which lieb_lattice and honeycomb_lattice_zigzag never refresh and rectangular_kagome_lattice keeps from the hexagonal cell. For the rectangular kagome cell the uniform-LDOS leak test is blind, because the sum along a1 vanishes for every odd m1. The mesh there is still not commensurate with the supercell along a2. The agent's oracle is B = inv([a1;a2])^T. lieb_lattice has b1=[1,0], b2=[0,1] against the oracle [[0.5,0],[0,0.5]], and the uniform LDOS of the 4x4 supercell leaks 0.333 of |FT(0)|. honeycomb_lattice_zigzag has [1,0],[0,1] against [[0.577,0],[0,0.333]] and leaks 0.148. rectangular_kagome_lattice has b1=[0.25,-0.144] against [0.25,0] and leaks 0.0, but q.(4 a2)/2pi is as much as 0.5 from an integer and a2.b1 = -0.5. After update_reciprocal() all leaks are below 3e-16 and the q.(4 a)/2pi are integers. commensurate_potential(lieb_lattice()) gives [nan,nan,nan], and after update_reciprocal() it gives [0.333,-0.667,0.333].

Repair proposed: At the root, lieb_lattice, honeycomb_lattice_zigzag and rectangular_kagome_lattice call g.update_reciprocal() as honeycomb_lattice does. In the consumers, commensurate_qmesh and commensurate_potential refresh the vectors first (g.update_reciprocal()) or compute them from a1, a2 as tmatrix.reciprocal_vectors does.

Related record: none (bugs_from_quantum_lattice.md item 1 is the angle keyword of cnpot, not the stale b1)

## 24. bug, wrong number: `spinwaves.py` (Holstein-Primakoff magnons wrong for spin length S != 1, Goldstone mode lost)

Status (`leaves-5`): confirmed by the verifier, fixed in 006bd11d (see "Repairs"); the finder marked it reproduced. Area `leaves`, line 167, `sites2coupling (SpinModel.hp_heisenberg, szsz)`.

sites2coupling adds cij[2,2] to the onsite term of site i without the spin length S_j, while the hopping carries sqrt(S_i S_j). The magnon of a ferromagnetic chain is then E(k) = J (2 - 2 S cos 2 pi k) and not 2 J S (1 - cos 2 pi k), so the Goldstone mode at k=0 is at 2J(1-S), negative for S > 1. sm.spins is a public attribute of SpinModel, documented as the spin lengths. The test tests/magnon/test_holstein_primakoff.py uses S=1 only, where the two agree. szsz goes through the same function.

Case: g = geometry.chain(); sm = spinwaves.SpinModel(g); sm.spins = 2.*np.ones(1); sm.hp_heisenberg(fun=lambda r1,r2: float(abs(norm(r1-r2)-1.)<1e-3)); E = lowest eigvalsh of sm.hamiltonian.get_hk_gen()([k,0,0]) at k = 0, 0.25, 0.5

Measured: S=2: E = -2.0, 2.0, 6.0 at k = 0, 0.25, 0.5. S=1: 0, 2, 4 (correct).

Oracle: Linear spin waves of the ferromagnetic chain, E(k) = 2 J S (1 - cos 2 pi k) = 0, 4, 8 for S=2, with the Goldstone zero at k=0.

Verifier: sites2coupling adds cij[2,2] to the onsite term without the spin length S_j, while the hopping carries sqrt(S_i S_j). The Goldstone mode then sits at 2J(1-S) on the chain. Ferromagnetic chain, sm.spins=[S], hp_heisenberg with J=1 at distance 1. S=1 gives 0, 2, 4 at k = 0, 0.25, 0.5. S=2 gives -2, 2, 6, against the analytic 2S(1-cos 2pi k) = 0, 4, 8. Second code path, the square lattice. hp_heisenberg with S=2 gives -4, 0, 4 at q=(0,0), (0.25,0), (0.5,0). The exchange-tensor route of the same SpinModel (add_exchange J=-1 at distance 1, a field of 0.01 along z to gap the Goldstone mode, minus 0.01 afterwards) gives 0, 4, 8, equal to 2S(2-cos qx-cos qy). With S=1 both routes give 0, 2, 4.

Repair proposed: ons[i,i] += cij[2,2]*spins[j]. The vector sqrt(S_i) is then a zero mode at k=0 also for unequal spins. The szsz check of the test (ons[0,0] equal to the sum of the couplings) becomes S-weighted.

Related record: none (unreferenced_modules.md keeps spinwaves.py and notes only the undefined genij of sites2coupling_sparse)

## 25. bug, wrong number: `chitk/chijax.py` (The site-basis device Lindhard kernel forms the energy denominator in single precision, so its default error grows as 1/delta)

Status (`backends-1`): confirmed by the verifier, fixed in 9d55d1d2 and ed44e14b (see "Repairs"); the finder marked it reproduced. Area `backends`, line 161, `_chi_from_tensors (called by chiAB_matrix_gpu and chi_matrix_kmesh_gpu)`.

Under pyqula.gpu.set_gpu(True), chi_prec=None resolves to "single" in chiAB_q. chiAB_matrix_gpu and chi_matrix_kmesh_gpu then cast dE and the frequencies to float32 and facs to complex64 before _chi_from_tensors forms D = facs/(dE - w + i delta). So the near cancellation dE - w is done in float32, and the error of D is about 6e-8 times max|dE|/delta, while the CPU single kernel (chiAB_matrix) and the pair-basis device kernel (pairchijax._chi_from_tensor) form D in double and round it after the division. The k-sum of chi_matrix_kmesh_gpu is also accumulated in the precision of the kernel (out = out + chik with chik complex64), which pairchijax avoids by casting each chik to complex128. The casts came with chi_prec itself (ebc9612b), so this is not a regression: the code never did what the record says.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=True); h.add_rashba(0.2); h.add_exchange([0.1,0.,0.3]); h.add_onsite(0.4) (a metal). gpu.set_gpu(True); chiAB_q(h, energies=np.linspace(0.05,2.5,30), q=[0.2,0.1,0.], nk=6, delta=delta, T=0.05, mode="matrix") with chi_prec left at None (single on the device), against the same call with gpu.set_gpu(False) and chi_prec="double". Control: chitk.pairchi.pair_chi0(h, pairs=[(0,0,(0,0,0)),(0,1,(0,0,0)),(1,2,(1,0,0)),(2,3,(0,1,0)),(3,3,(0,0,0))], q=[0.2,0.1,0.], same energies, nk=6, T=0.05) on the device in single.

Measured: Relative error of the device default against CPU double: 4.2e-6 at delta=1e-2, 3.6e-5 at 1e-3, 5.5e-5 at 1e-4. The same single-precision GEMM with D formed in double and then rounded: 1.6e-7, 2.3e-7, 1.6e-7. pair_chi0 on the device in single: 1.3e-7 at delta=1e-3 and 1.4e-7 at 1e-4. On one k-point (k=(0.13,0.31,0), q=(0.21,0.07,0)) with the frequencies 0.37*delta above the six largest transitions (max|dE|=2.73): chiAB_matrix_gpu(chi_prec="single") is 1.7e-6, 2.4e-5 and 7.6e-4 off at delta=1e-2, 1e-3, 1e-4, the CPU single kernel 2.0e-7, 5.1e-8, 3.8e-8. At delta=1e-3 the error is already above the 1e-5 that the record gives as the bound of the bare response in single.

Oracle: chiAB_q on the CPU in double precision; the pair-basis device kernel in single as a control

Verifier: chiAB_matrix_gpu and chi_matrix_kmesh_gpu cast dE and the frequencies to float32, and facs to complex64, before forming D = facs/(dE-w+i delta). The rounding of dE and w to float32 then gives an error of about 6e-8*|dE|/delta. pairchijax forms D in double and rounds it afterwards. The record gpu_rpa_spin_response.md, Tier 4, says only TA/TB and the GEMM are complex64, so it does not describe this. Mechanism in numpy, with 2000 transitions dE uniform in [-2.7,2.7] and w = dE + 0.37 delta. D formed in float32 has a maximum relative error of 2.1e-5, 2.0e-4 and 1.8e-3 at delta = 1e-2, 1e-3, 1e-4. D formed in double and then rounded has 3e-8, 1e-8 and 3e-8. End to end, with jax on the CPU under gpu.set_gpu(True): a spinful honeycomb with add_rashba(0.2), add_exchange([0.1,0,0.3]) and add_onsite(0.4), chiAB_q at q=(0.2,0.1), nk=6, T=0.05, 30 energies in [0.05,2.5], chi_prec left at its default, against CPU double. The relative error is 4.2e-6, 3.6e-5 and 5.5e-5 at delta = 1e-2, 1e-3, 1e-4, above the 1e-5 that the record gives as the bound of the bare response in single at delta <= 1e-3.

Repair proposed: Pass facs as complex128 and dE and the frequencies as float64 to _chi_from_tensors, form D in double and cast it to the GEMM dtype before the product, with the dtype as a static argument, exactly as pairchijax._chi_from_tensor does; cast each chik to complex128 before the k-sum. One test: the device single response of a metal at delta=1e-4 within a few 1e-7 of CPU double.

Related record: gpu_rpa_spin_response.md, Tier 4, "Device" says only TA/TB and the per-frequency GEMM run in complex64, and its "Accuracy" paragraph concludes from the Neel honeycomb at one delta that moving more of the kernel to double recovers nothing; the code also forms the denominators in float32, and the error is delta-dependent. bug_audit_5.md near line 1094 is the TF32 precision of the products, a different defect.

## 26. bug, crash: `kondotk/rotorspectrum.py` (The spectral function of a 3D Anderson lattice raises at every broadening: the Hubbard width cannot meet its 1e-3 target within the k-mesh cap)

Status (`kondo-anderson-1`): confirmed by the verifier; the finder marked it reproduced. Area `kondo-anderson`, line 246, `hubbard_widths (called by rotor_spectral_function, AndersonLatticeHamiltonian.get_composite_spectral_function)`.

hubbard_widths doubles a uniform k-mesh from 8 per direction until the Gaussian-smoothed golden-rule width Gamma(E) changes by less than 1e-3 of its integral (L1 over the grid). It raises once nk**dim passes HUBBARD_MESH_CAP = 2**17. The width comes from linear tetrahedra, whose error falls as nk**-2 and is smooth in energy, so the smoothing by delta does not reduce it. In 3D the doubling goes 8, 16, 32, then 64**3 = 262144 is above the cap. The last test it can make is 16 against 32, and that change is about 1% on a cubic band, so the call always raises. The message tells the user to raise delta, but delta has no effect on the failure: it raises even at delta = 1.0. So get_composite_spectral_function cannot be used on any 3D AndersonLatticeHamiltonian, while the loop, get_moment_spinchi and every Kondo-lattice response work in 3D. 1D and 2D are not affected: the square lattice reaches 7.7e-4 at nk=128, inside the cap. The record checked the tetrahedron width in 1D and 2D and says the mesh starts at 8 so as not to hit the cap in 3D. It does not record that 3D still never converges.

Case: hc = geometry.cubic_lattice().get_hamiltonian(has_spin=True); h2 = AndersonLatticeHamiltonian(hc).get_mean_field_hamiltonian(U=4.0, V=1.0, nk=4, T=0.05), which converges with Z = 0.170; then h2.get_composite_spectral_function(nk=4, delta=d) for d = 0.02 (the default), 0.1, 0.2, 0.4 and 1.0. Control: the same with geometry.square_lattice() at delta=0.02.

Measured: Every delta raises ValueError: 'the width of the Hubbard poles does not converge on a k-mesh of 131072 points with the broadening delta=...: use a larger delta'. The square lattice returns normally. The agent traced the L1 relative change of the smoothed Gamma(E) by mesh on the cubic lattice. At delta=0.05 it is 4.4% (nk 8 to 16), 1.1% (16 to 32) and 0.20% (32 to 48, a mesh the doubling never reaches). At delta=0.4 it is 3.8%, 0.94% and 0.18%. The ratio of 4.0 per doubling is the nk**-2 law, and it does not depend on delta. Gamma(0) goes 0.955, 0.909, 0.899, 0.898, towards 2*pi*rho(0)*t**2 = 0.898 with rho(0) = 0.143, the cubic DOS per spin. The total channel weight is 2.0 on every mesh, so the normalization is right; only the stopping rule fails.

Oracle: A valid input (a converged 3D mean field) should not raise. The same routine converges in 1D and 2D. The 3D width converges as nk**-2 to the analytic 2*pi*rho(0)*t**2.

Verifier: A converged 3D Anderson lattice raises in get_composite_spectral_function at every broadening, because the 1e-3 stopping rule of hubbard_widths cannot be met by the doublings 8, 16, 32 that fit under HUBBARD_MESH_CAP. The change per doubling falls by 4 (the nk^-2 error of linear tetrahedra) and does not depend on delta, so the advice of the message, a larger delta, cannot help. The width itself converges to the right value. anderson_lattice.md records that the mesh starts at 8 so that 3D makes a comparison before the cap, and checks the tetrahedron width in 1D and 2D only; no test runs the 3D spectral function. geometry.cubic_lattice(), spinful, AndersonLatticeHamiltonian, get_mean_field_hamiltonian(U=4.0, V=1.0, nk=4, T=0.05) converges; get_composite_spectral_function(nk=4, delta=d) raises the ValueError of the cap for d = 0.02, 0.2 and 1.0. With a copy of hubbard_widths that prints the test quantity: L1 change of the smoothed Gamma over its integral, delta=0.05: 4.38e-2 (8 to 16), 1.11e-2 (16 to 32); delta=0.4: 3.77e-2, 9.4e-3; from a start of 12 at delta=0.4: 1.67e-2 (12 to 24), 4.2e-3 (24 to 48). The ratio is 4.0 per doubling at both broadenings. Gamma at the band centre: 0.909, 0.899, 0.898 at nk = 16, 32, 48, against 2 pi rho(0) V^2 = 0.897 with the cubic density of states 0.1427 per spin. Control: the square lattice with the same U, V, T at nk=8 and delta=0.02 returns; its changes are 8.0e-2, 2.9e-2, 7.8e-3, 1.7e-3, 2.5e-4, so it passes only at 128 to 256. Severity by the verifier: crash.

Repair proposed: Make the stopping rule reachable in 3D. Options: test the change of the Richardson-extrapolated width, (4*Gamma_2nk - Gamma_nk)/3, since the tetrahedron error is nk**-2; or a looser target in 3D (around 1e-2, still far below the error of the golden-rule estimate itself); or a cap on memory (points times conduction orbitals squared) instead of on points, with a growth factor below 2, so that 3D reaches nk of about 64 to 100. The error message should not advise a larger delta, since delta does not control this error. Verifier's note: A larger cap is not a repair: from the ratio of 4 the first doubling below 1e-3 in 3D is 64 to 128, which is 2.1e6 k-points. The Richardson option of the finder, a test on (4 Gamma_2nk - Gamma_nk)/3, uses the nk^-2 law and is the one that makes the rule reachable; it also gives 2D a margin, since the square lattice passes only at the last doubling the cap allows. The message should not advise a larger delta.

Related record: none (anderson_lattice.md, 'The width of the Hubbard bands from the golden rule', checks 1D and 2D and lists 2D and 3D among 'Not checked' only for the position of the peaks)

## 27. bug, crash: `htk/mode.py` (turn_spinful of a sparse Hamiltonian densifies every matrix: MemoryError at 10000 orbitals, N^2 memory below)

Status (`core-hamiltonian-3`): confirmed by the verifier; the finder marked it reproduced. Area `core-hamiltonian`, line 55, `turn_spinful`.

For a sparse Hamiltonian turn_spinful calls turn_dense, doubles the spin, then turn_sparse. algebra.todense refuses any sparse matrix of dimension >= algebra.maxsize (10000), so add_exchange, add_zeeman, add_magnetism, add_rashba and add_kane_mele on a spinless sparse Hamiltonian of 10000 orbitals or more raise MemoryError. Below that every hopping matrix is held dense, 16 N^2 bytes each (1.3 GB per matrix at N=9000, times the number of cells). A spinless geometry above limits.densedimension is sparse by default, so no is_sparse= is needed to hit it. The round trip buys nothing: increase_hilbert.spinful already returns a sparse matrix built from the COO entries (spinful_sparse), also on the dense branch.

Case: g = geometry.chain(10000); h = g.get_hamiltonian(has_spin=False, is_sparse=True); h.add_exchange([0.,0.,0.1]). Control: g = geometry.chain(6); the spinless sparse h1.turn_spinful() against g.get_hamiltonian(has_spin=True, is_sparse=True).

Measured: MemoryError 'refusing to densify a sparse matrix larger than algebra.maxsize' raised by algebra.todense through turn_dense. The control gives the spinful build exactly (max difference 0). Cost now O(N^2) per matrix in time and memory, after the fix O(nnz).

Oracle: the same Hamiltonian built spinful from the start, g.get_hamiltonian(has_spin=True, is_sparse=True), works at any size and gives the same matrices

Verifier: htk/mode.turn_spinful on a sparse Hamiltonian calls turn_dense, doubles the spin and calls turn_sparse. turn_dense goes through algebra.todense, which refuses a sparse matrix of dimension algebra.maxsize or more and otherwise builds the dense matrix. increase_hilbert.spinful already builds the doubled matrix from the COO entries, so the round trip is not needed. get_hamiltonian is sparse by default above limits.densedimension, so a large spinless geometry reaches this with no keyword. Not recorded. Reproduced with algebra.maxsize lowered to 40, so that the refusal comes without a large system: geometry.chain(40), spinless, is_sparse=True; add_exchange([0,0,0.1]), add_zeeman([0,0,0.1]), add_rashba(0.1) and turn_spinful() all raise MemoryError from algebra.todense, called by the function of turn_dense inside modify_hamiltonian_matrices. Control at chain(6): the sparse turn_spinful equals g.get_hamiltonian(has_spin=True, is_sparse=True) exactly (maxdiff 0) and stays sparse. Timing script at the small size (100 sites): maxdiff 0 between the round trip and spinful_sparse applied directly. The agent added a warm-up of both paths on a 4-site chain; the script runs with AUDIT_SMALL=1 through the wrapper. The agent did not run the size 10000 itself. Severity by the verifier: crash.

Repair proposed: In the sparse branch apply increase_hilbert.spinful_sparse(m) (spinful_sparse(m, conj(m)) for enforce_tr) through modify_hamiltonian_matrices directly and set has_spin, with no turn_dense/turn_sparse. Verifier's note: For enforce_tr the direct call is spinful_sparse(m, np.conjugate(m)), which the timing script does not check.

Related record: none (conductivitytk/kubo.py and transporttk/central.py comment that turn_spinful returns sparse matrices on a dense Hamiltonian, which is not this; sparse_kpm_mean_field.md lists the bmat cost of add_magnetism, not the densification)

Timing script: `core-hamiltonian_2.py` (checked by the verifier: true).

## 28. bug, crash: `algebra.py` (algebra.is_zero densifies its matrix: add_peierls on a large sparse Nambu Hamiltonian raises MemoryError)

Status (`core-hamiltonian-4`): confirmed by the verifier; the finder marked it reproduced. Area `core-hamiltonian`, line 410, `is_zero (called by multihopping.MultiHopping.is_zero, line 69)`.

algebra.is_zero calls todense, which refuses a sparse matrix of dimension >= algebra.maxsize and otherwise builds the N^2 dense matrix just to look for a nonzero entry. MultiHopping.is_zero, and h.is_zero() with it, loops it over every cell. The callers are peierls._orbitals_per_site (every add_peierls, add_periodic_peierls and nonuniform field on a Nambu Hamiltonian checks that the pairing is zero), transporttk.didv._lead_is_superconducting and transporttk.central._num_superconducting. A sparse Nambu island or supercell of 2500 sites or more cannot take an orbital field. The threshold is also absolute (1e-6).

Case: g = geometry.square_lattice().get_supercell(50); g.dimensionality = 0; h = g.get_hamiltonian(is_sparse=True); h.setup_nambu_spinor(); h.add_peierls(0.001). Same failure with g = geometry.chain(2500), h.setup_nambu_spinor(), h.get_anomalous_hamiltonian().is_zero().

Measured: MemoryError 'refusing to densify a sparse matrix larger than algebra.maxsize', raised in MultiHopping.is_zero -> algebra.is_zero -> algebra.todense, for a 10000x10000 sparse Nambu Hamiltonian with zero pairing.

Oracle: the zero test needs only the stored entries: m.count_nonzero()==0, or max|m.data| below the tolerance, which a 10000-dimensional sparse matrix answers without densifying

Verifier: algebra.is_zero calls todense before it looks for a nonzero entry, so it refuses a sparse matrix of dimension algebra.maxsize or more and builds the N^2 matrix below that. MultiHopping.is_zero loops it over every cell, and add_peierls on a Nambu Hamiltonian calls it on the anomalous part (peierls.py line 50), as do transporttk.didv and transporttk.central. The zero test needs only the stored entries. Not recorded. Reproduced with algebra.maxsize lowered to 40: geometry.chain(10) with dimensionality 0, spinful, is_sparse=True, setup_nambu_spinor() gives a sparse Hamiltonian of dimension 40 with zero pairing. add_peierls(0.001) and get_anomalous_hamiltonian().is_zero() both raise MemoryError, with the chain algebra.todense, algebra.is_zero, MultiHopping.is_zero, Hamiltonian.is_zero; the build of the Nambu spinor itself works. The agent did not run the size 10000 itself. Severity by the verifier: crash.

Repair proposed: In algebra.is_zero test a sparse matrix on its data: return m.nnz==0 or np.max(np.abs(m.data))<tol, and use np.asarray only for a dense one. Verifier's note: For a sparse matrix the test is m.nnz == 0 or max|m.data| below the tolerance. The tolerance 1e-6 is absolute, which is a separate small point.

## 29. bug, crash: `bsetk/interaction.py` (Every bsetk consumer of h.V raises on the mean field of the sparse KPM engine)

Status (`bse-2`): confirmed by the verifier; the finder marked it reproduced. Area `bse`, line 72, `bare_interaction`.

The sparse KPM engine (Vinteraction_kpm on a Hamiltonian built with is_sparse=True, scftk/densitydensity_kpm.py) stores h.V as csr_matrix entries. bare_interaction converts each entry with np.array(m, dtype=np.complex128), which raises TypeError: must be real number, not csr_matrix. So TruncatedTDHF with rho="kpm" or "exact", magnon_energies, goldstone_residual and BSE all fail on that state. method_combinations.md, candidate 2, describes the real-space TDHF as the operator on the truncated density matrix of the sparse KPM mean field, and rho="kpm" exists for that input, so the intended pipeline cannot start. With the same entries converted to dense arrays every consumer runs, so this one conversion is the whole crash. Behind it sits a scaling defect: bare_interaction and realspace._fold (np.array(m.todense()), line 100) densify W to n x n per lattice vector, which a system of 10^5 sites cannot hold, so a fix that only densifies would trade the crash for an O(n^2) allocation.

Case: g = geometry.chain().get_supercell(16); g.get_sublattice(); h0 = g.get_hamiltonian(has_spin=True, is_sparse=True); h = h0.get_mean_field_hamiltonian_kpm(U=4.0, filling=0.5, mf="antiferro", nk=1, npol=300); then TruncatedTDHF(h, radius=3, rho="kpm", npol=300), TruncatedTDHF(h).goldstone_residual(), spinflip.magnon_energies(h, nk=1), spinflip.goldstone_residual(h, nk=1), BSE(h, nk=1)

Measured: All five raise TypeError: must be real number, not csr_matrix, at interaction.py line 72 (h.V entries are csr_matrix, the state is a Neel ring with sz = -0.769, 0.769).

Oracle: The same h with h.V replaced by {d: m.toarray()}: all five run, magnon energies 0, 0.374583, 0.374583, BSE 0, 0, 0.374583, Goldstone residual 1.6e-6 (the KPM floor at npol=300).

Verifier: The agent reproduced it: the KPM mean field of a Hamiltonian built with is_sparse=True stores h.V as csr_matrix (densitydensity_kpm.py converts v before the loop and writes it to the result), and bare_interaction calls np.array(m, dtype=complex) on each entry, which raises TypeError. Every consumer in bsetk goes through it. The crash needs is_sparse=True: the KPM loop on a dense Hamiltonian stores ndarrays, and this is the only case that tests/magnon/test_realspace_tdhf.py covers. realspace._fold already has a branch for sparse entries, and method_combinations.md names the sparse KPM mean field as the input of the real-space TDHF, so the input was meant to work. _fold turns each sparse entry dense (todense) before making it csr again, which is the n x n allocation the finder mentions. Not recorded in method_combinations.md, sparse_kpm_mean_field.md or open_items.md. geometry.chain().get_supercell(12) with get_sublattice(), U=4, filling=0.5, mf='antiferro', nk=1. Sparse engine (is_sparse=True, get_mean_field_hamiltonian_kpm, npol=300): h.V entries are csr_matrix, sz = -0.769, 0.769; magnon_energies, goldstone_residual, BSE, TruncatedTDHF(radius=3, rho='kpm', npol=300) and TruncatedTDHF(radius=None).goldstone_residual() all raise 'TypeError: must be real number, not csr_matrix'. The same KPM loop on a dense h: h.V entries are ndarray. The agent's oracle, the exact dense loop on the same ring (tol=1e-10): magnon energies 0, 0.489761, 0.489761, 0.851390, Goldstone residual 7.4e-12. The sparse state with h.V turned dense by toarray: every consumer runs, magnon energies 0, 0.489750, 0.489750, 0.851384, Goldstone residual 1.7e-6, meaning the state of the sparse engine is right to the KPM floor and the conversion is the whole crash. Severity by the verifier: crash.

Repair proposed: Accept scipy sparse entries in V2dict and bare_interaction. Keep them sparse for TruncatedTDHF (2*m, and _require_real on m.data), and change _fold to sp.csr_matrix(m) without todense, since a dense n x n W defeats rho="kpm". In the pair-basis routes (kernel, factorize, convolution, spinflip, screening) convert to dense with .toarray(), where the size is the unit cell. Verifier's note: A repair that only turns h.V dense in bare_interaction fixes the crash for small cells but keeps the n x n matrices per lattice vector on the real-space route, in bare_interaction and in _fold. For TruncatedTDHF the entries should stay sparse (2*m, and the real check on m.data).

Related record: none; method_combinations.md candidate 2 names the sparse KPM mean field as the input of the real-space TDHF, and its Not done and Not tried lists do not mention this

## 30. bug, crash: `chitk/chiAB.py` (imode='adaptive' raises ImportError on every input, and behind it fails in 2D and is inaccurate in 1D)

Status (`chi-3`): confirmed by the verifier; the finder marked it reproduced. Area `chi`, line 346, `chiAB_q`.

The adaptive branch of chiAB_q does 'from . import integration', which looks for pyqula.chitk.integration; the module is pyqula.integration, so h.get_chi(imode='adaptive') and chiAB_q(imode='adaptive') raise ImportError for any Hamiltonian, 0D included. No test reaches the branch (the GPU test only checks its refusal). With the import repaired, two more layers appear. In 2D, getk([x,y]) adds a list of two components to the three-component q of _q_vector, and numpy fails to broadcast (2,) with (3,). In 1D it runs but integration.integrate_matrix uses an absolute eps=0.1 and starts Simpson from the whole interval, the failure that integrate_matrix_panels documents for periodic integrands, so the result is far from the converged grid, with an imaginary part at w=0 where there is none.

Case: h = geometry.chain().get_hamiltonian(has_spin=False); h.add_onsite(0.3); chiAB_q(h, energies=[0.,0.5,1.0], q=[0.2,0,0], delta=0.1, T=0.1, imode='adaptive'). 2D: geometry.square_lattice().get_hamiltonian(has_spin=False), chiAB_q(h, energies=[0.], q=[0.2,0.], imode='adaptive', delta=0.1). Reference: the same call with the grid, nk=4000.

Measured: As shipped: ImportError, cannot import name 'integration' from 'pyqula.chitk'. With pyqula.integration patched in: 2D raises ValueError, operands could not be broadcast together with shapes (2,) (3,). 1D gives -0.19025+0.00859i, -0.25018+0.01670i, -0.37896+0.04083i at w=0, 0.5, 1.0, against -0.18616+0i, -0.19719+0.00476i, -0.24067+0.01513i from the grid at nk=4000, a largest difference of 0.141.

Oracle: the grid sum of chiAB_q at nk=4000

Verifier: chitk has no integration module, so 'from . import integration' fails for every input, 0D included. The agent aliased pyqula.integration under that name in its script, without touching the source, to see the two layers behind: 2D fails to add a two-component k to the three-component q, and 1D runs with the absolute eps=0.1 and is far from the grid. The records only say that the adaptive route stays on the CPU and keeps its own kernel (gpu_rpa_spin_response.md, chi_grid_kernel.md), not that it does not run. Chain, has_spin=False, add_onsite(0.3); chiAB_q(energies=[0,0.5,1.0], q=[0.2,0,0], delta=0.1, T=0.1, imode='adaptive'): ImportError, cannot import name 'integration' from 'pyqula.chitk'; the same for a 0D island of 4 sites. With the alias: 1D gives -0.19025+0.00859i, -0.25018+0.01670i, -0.37896+0.04083i against -0.18616, -0.19719+0.00476i, -0.24067+0.01513i from the grid at nk=4000, largest difference 0.1407. 2D square lattice, q=[0.2,0.]: ValueError, operands could not be broadcast together with shapes (2,) (3,).

Repair proposed: The branch has never run since it moved into chitk, so the simplest is to remove imode='adaptive' (dead code, as the maintainer allows). To keep it: import from .. integration, build k as a three-component vector ([k,0,0] in 1D, [x,y,0] in 2D) before k+q, and use integrate_matrix_panels with a tolerance tied to delta and to the size of chi, not the absolute eps=0.1. Verifier's note: Removing imode='adaptive' is consistent with the rule on dead code, since the branch cannot have run since the move into chitk. The GPU refusal test of the branch then goes with it.

Related record: none (chi_grid_kernel.md only says the adaptive integration keeps its own kernel)

## 31. bug, crash: `chitk/localspinchi.py` (localspinchi raises at T=0 and for a q of two components, which chiAB_q takes)

Status (`chi-4`): confirmed by the verifier; the finder marked it reproduced. Area `chi`, line 126, `_pair_factors, spin_chi, bare_raising_chi, static_kernel_eigenvalues`.

_pair_factors computes beta = 1./T, so T=0 raises ZeroDivisionError, while chiAB_q and the rest of the package read T=0 as step occupations. The q of spin_chi, bare_raising_chi and static_kernel_eigenvalues goes to _bubble_at_q as np.array(q) and is added to the three-component k-points of get_kmesh, so q=[qx,qy] on a 2D lattice fails to broadcast; chiAB_q pads q to three components through _q_vector since the commit that fixed the same failure there. The module is the CPU route of SpinonHamiltonian.get_spinchi_full when only q, energies, nk, delta and T are given, of SpinonHamiltonian.get_rpa_stiffness(q), and of KondoLatticeHamiltonian.get_moment_spinchi (kondotk.momentchi), so a 2D spinon or Kondo-lattice user with q=[0.5,0.5] or T=0 gets an exception. With T>0 and a three-component q the module agrees with chiAB to 1e-16 on all four of its routes.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True); h.add_exchange([0.,0.,0.3]); localspinchi.bare_spin_chi(h, q=[0.1,0.23,0.], T=0., nk=10, delta=0.05, energies=[-0.3,0.1,0.6]) and localspinchi.bare_spin_chi(h, q=[0.1,0.23], nk=10, delta=0.05, energies=[-0.3,0.1,0.6]). Reference: rpa.chi_ops_RPA(h, ops=spinchi._full_spin_operators(h), q=..., T=0., same nk, delta, energies).

Measured: T=0: ZeroDivisionError, division by zero; chi_ops_RPA at T=0 returns a finite response, max|chi| = 0.1114. q=[0.1,0.23]: ValueError, operands could not be broadcast together with shapes (100,3) (2,). At T=0.01 and q=[0.1,0.23,0.] the two routes agree to 8e-17.

Oracle: chiAB_q (chi_ops_RPA) on the same Hamiltonian, which takes both inputs

Verifier: _pair_factors computes beta=1./T, and spin_chi, bare_raising_chi and static_kernel_eigenvalues pass np.array(q) to _bubble_at_q, which adds it to the three-component mesh. SpinonHamiltonian.get_spinchi_full and get_rpa_stiffness and kondotk.momentchi forward q and T unchanged, so the user reaches both failures. The T=0 half is mentioned in a record, not as an open item: topological_invariants.md says route 3 keeps T=1e-3 because the Fermi function of localspinchi divides by T. The two-component q is not recorded. Honeycomb, has_spin=True, add_exchange([0,0,0.3]), nk=10, delta=0.05, energies=[-0.3,0.1,0.6]. localspinchi.bare_spin_chi(q=[0.1,0.23,0.], T=0.): ZeroDivisionError; chi_ops_RPA with the same inputs returns max|chi| = 0.11141. bare_spin_chi(q=[0.1,0.23]): ValueError, shapes (100,3) (2,); chi_ops_RPA with the same q returns max|chi| = 0.11066. At T=0.01 and q=[0.1,0.23,0.] the two routes agree to 8.3e-17.

Repair proposed: Pad q with chiAB._q_vector at the top of spin_chi, bare_raising_chi and static_kernel_eigenvalues (and of the q argument of _bubble_at_q). In _pair_factors take the occupations of gridchi.occupations (a step at T<=0) and f' = -f(1-f)/T for T>0 and zero at T=0, as gridchi.lindhard_factors does.

## 32. bug, crash: `wanniertk/wannierize.py` (get_wannier_hamiltonian crashes on a sparse Hamiltonian, which h.get_supercell returns)

Status (`wannier-3`): confirmed by the verifier; the finder marked it reproduced. Area `wannier`, line 392, `get_wannier_hamiltonian (hamiltonian_k), _default_disentanglement_trial_vectors, _build_overlaps`.

hamiltonian_k returns h.get_hk_gen()(k), which is a scipy sparse matrix when h.is_sparse. np.linalg.eigh in _default_disentanglement_trial_vectors (line 392, reached through _default_trial_vectors) gets it and raises LinAlgError; _build_overlaps would fail the same way at np.asarray(..., dtype=complex) (line 823). h.get_supercell(n) returned a sparse Hamiltonian in the three cases tested (1D chain times 3, honeycomb times 2, cubic times 2), even at 4 orbitals, so Wannierizing a supercell Hamiltonian fails. The same Hamiltonian after turn_dense() Wannierizes without trouble.

Case: g=geometry.honeycomb_lattice(); h=g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); hs=h.get_supercell(2); hs.get_wannier_hamiltonian(bands=[0,3], nk=4). Also geometry.chain() with get_supercell(3) and geometry.cubic_lattice() with get_supercell(2), bands=[0,0], nk=4.

Measured: hs.is_sparse is True; LinAlgError: 0-dimensional array given. Array must be at least two-dimensional. Same error for the chain and cubic supercells.

Oracle: hd=hs.copy(); hd.turn_dense(); hd.get_wannier_hamiltonian(bands=[0,3], nk=4) runs and gives a total spread of 1.7726.

Verifier: hamiltonian_k returns hk_gen(k) as it is, a scipy sparse matrix for a sparse Hamiltonian, and np.linalg.eigh in the default trial vectors receives it. h.get_supercell returns a sparse Hamiltonian even for 8 and 3 orbitals. The docstring does not ask for a dense input and the module has no is_sparse check; the output is set dense. The dense copy of the same Hamiltonian works. Honeycomb, has_spin=False, add_sublattice_imbalance(0.5), get_supercell(2): is_sparse True, dimension 8; get_wannier_hamiltonian(bands=[0,3], nk=4): LinAlgError, 0-dimensional array given. After copy and turn_dense(): runs, total spread 1.7726, bands at the mesh point (0.25,0.5) reproduced to 1e-14. Chain, get_supercell(3): is_sparse True, the same LinAlgError for bands=[0,0], nk=4.

Repair proposed: In get_wannier_hamiltonian, make hamiltonian_k return a dense array (call .toarray() when the Bloch matrix is sparse), or work on a dense copy when h.is_sparse. The routine diagonalizes densely at every k anyway.

## 33. bug, crash: `topologytk/green.py` (szberry, valleyberry and szvalleyberry raise TypeError on a sparse Hamiltonian, every supercell included)

Status (`operators-spectra-3`): confirmed by the verifier; the finder marked it reproduced. Area `operators-spectra`, line 196, `berry_operator (sparse branch), reached from operators.get_operator_berry`.

operators.get_operator_berry passes operator= to topology.berry_operator. The dense branch forwards it to berry_green_generator, which applies it. The sparse branch forwards the same kwargs to berry_green_generator_sparse, which has no operator argument. So h.get_bands(operator="szberry"), and any other use of the three operator Berry curvatures, raises on a sparse Hamiltonian. h.get_supercell() returns a sparse Hamiltonian by default (multicell.supercell_hamiltonian has sparse=True), so they fail on every supercell. The operator "berry" alone works on both.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=True); h.add_kane_mele(0.1); hs = h.copy(); hs.turn_sparse(); hsc = h.get_supercell(2); X.get_bands(kpath=[[0.3,0.3,0.]],operator="szberry",write=False) for X = h and hs, and hsc.get_bands(kpath=[[0.6,0.6,0.]],operator="szberry",write=False)

Measured: Dense: szberry gives -4.455, -4.455, 4.455, 4.455. Sparse, and supercell(2) with is_sparse True: TypeError, berry_green_generator_sparse() got an unexpected keyword argument 'operator'. The operator "berry" gives 4.455 dense and 4.467 sparse.

Oracle: The dense Hamiltonian with the same operator, which returns values.

Verifier: The sparse branch of topologytk.green.berry_operator passes **kwargs, with operator= in it, to berry_green_generator_sparse, whose signature has no operator. get_supercell returns a sparse Hamiltonian. degenerate_operators.md notes that the sparse Berry operator has no matrix, and does not record this failure. Spinful honeycomb with Kane-Mele 0.1. Dense at k=[0.3,0.3,0]: szberry gives [-4.455,-4.455,4.455,4.455] and berry [-4.455,4.455,-4.455,4.455]. After turn_sparse: szberry raises TypeError (berry_green_generator_sparse() got an unexpected keyword argument 'operator'), berry gives +-4.467. get_supercell(2) has is_sparse True and szberry raises the same TypeError, while berry returns values. valleyberry and szvalleyberry go through the same call, by reading.

Repair proposed: In the sparse branch, take operator out of kwargs and apply it to the vector, w2 = operator(bk(k)(e)(delta*w),k=k), that is O B w. Its real expectation value is <w|(OB+BO)/2|w>, the Hermitian part the dense branch takes. Or refuse with a message that names the dense route. Verifier's note: A refusal that names the dense route is the smaller repair. If the operator is applied in the sparse branch, check it against the dense values.

Related record: none (item 4 of bugs_from_quantum_lattice.md repaired the sparse Berry operator without an operator)

## 34. bug, crash: `spectrum.py` (get_filling of a spinful Nambu Hamiltonian raises for nk given per direction)

Status (`operators-spectra-4`): confirmed by the verifier; the finder marked it reproduced. Area `operators-spectra`, line 599, `get_filling_spinful_nambu`.

get_filling_spinful_nambu normalizes by fac = 1/nk**dimensionality, and not by the number of kpoints that get_eigenvectors used. kmesh and the normal-state branch of get_filling accept nk as a list, one number per direction. With such a list the Nambu branch raises TypeError. The normal-state branch divides by the number of eigenvalues and takes the same nk.

Case: g = geometry.square_lattice(); h = g.get_hamiltonian(has_spin=True); h.add_onsite(0.5); h.get_filling(nk=6); h.get_filling(nk=[6,6]); then h.add_swave(0.1); h.get_filling(nk=6); h.get_filling(nk=[6,6])

Measured: Normal state: 0.361111 for nk=6 and for nk=[6,6]. Nambu: 0.362750 for nk=6, and TypeError (unsupported operand type(s) for ** or pow(): 'list' and 'int') for nk=[6,6].

Oracle: The normal-state branch, which takes nk=[6,6] and gives the same filling as nk=6.

Verifier: get_filling_spinful_nambu computes fac = 1./(nk**h.dimensionality), which fails for an nk given per direction. The normal-state branch accepts the list. Spinful square lattice, onsite 0.5. Normal state: 0.361111 for nk=6 and for nk=[6,6]. With s-wave 0.1: 0.362750 for nk=6, and TypeError (unsupported operand type(s) for ** or pow(): 'list' and 'int') for nk=[6,6] and nk=[6,4]. The agent's oracle for nk=6 is the BCS occupation, the mean of (1 - xi/sqrt(xi^2+0.1^2))/2 on the 6x6 mesh, 0.362750. Severity by the verifier: crash, minor.

Repair proposed: Divide by the number of kpoints in hand, len(es)//h.intra.shape[0], as the normal branch divides by len(es). The vectorized form in operators-spectra-9 does this. Verifier's note: The vectorized form of operators-spectra-9 repairs it. It gives 0.362750 for nk=[6,6].

## 35. bug, crash: `multilayers.py` (multilayers.honeycomb_ribbon crashes for a spinless ribbon and builds a zigzag ribbon when armchair is asked)

Status (`geometry-builders-6`): confirmed by the verifier; the finder marked it reproduced. Area `geometry-builders`, line 162.

build_honeycomb_bilayer and build_honeycomb_trilayer call add_interlayer for the intercell matrix without has_spin, so the default has_spin=True gives a 2N x 2N block where the spinless intercell matrix is N x N, and the sum raises. Separately, honeycomb_ribbon(rtype="armchair") calls honeycomb_zigzag_ribbon (line 14), and the guard that should refuse armchair tests the misspelled string "amrchair", so it never fires and a zigzag bilayer is returned for an armchair request.

Case: multilayers.honeycomb_ribbon(n=2,has_spin=False); and multilayers.honeycomb_ribbon(n=2,rtype="armchair") against rtype="zigzag".

Measured: has_spin=False: ValueError, operands could not be broadcast together with shapes (16,16) (32,32) (16,16). rtype="armchair" and rtype="zigzag" give identical positions and the same a1 = [1.732,0,0], the zigzag period.

Oracle: A spinless ribbon has N x N blocks; an armchair ribbon of the honeycomb lattice has period 3 along its axis.

Verifier: Both builders call add_interlayer for the intercell term without has_spin, so a spinless ribbon crashes. The trilayer also omits has_spin in its intracell call (line 195). rtype='armchair' builds honeycomb_zigzag_ribbon, and the guard tests the misspelled 'amrchair', so it never fires. multilayers.honeycomb_ribbon(n=2,has_spin=False) raises ValueError: operands could not be broadcast together with shapes (16,16) (32,32) (16,16). honeycomb_ribbon(n=2,rtype='armchair') and rtype='zigzag' give identical positions (np.allclose True) and the same a1 = [1.732,0,0].

Repair proposed: Pass has_spin=h.has_spin to add_interlayer for the intercell term in both builders; build the armchair case from honeycomb_armchair_ribbon, or raise NotImplementedError for rtype="armchair" (fix the misspelled guard).

Related record: hopping_range.md names build_honeycomb_bilayer as a legacy reader that fails on a multicell Hamiltonian; the spinless crash and the armchair request are different defects, not recorded

## 36. bug, crash: `filling.py` (set_filling KPM route imports scipy cumtrapz, removed in scipy 1.14)

Status (`leaves-6`): confirmed by the verifier; the finder marked it reproduced. Area `leaves`, line 131, `set_average_filling (h.set_filling)`.

The KPM route of set_average_filling imports scipy.integrate.cumtrapz, which scipy removed in version 1.14. set_average_filling takes this route by itself when h.intra.shape[0] > algebra.maxsize = 10000 (it prints Using KPM in set_filling), so h.set_filling raises ImportError on every Hamiltonian above 10000 orbitals, after it has computed the KPM DOS. By reading, the same route also integrates the KPM DOS only on np.linspace(-5,5,1000), so once the import is repaired a spectrum wider than [-5,5] gets the Fermi level of the states inside the window only.

Case: h = geometry.chain().get_hamiltonian(has_spin=False); h.set_filling(0.3, mode="KPM", nk=20), with scipy 1.18.0

Measured: ImportError: cannot import name 'cumtrapz' from 'scipy.integrate'

Oracle: The ED route of the same call runs. scipy 1.18 provides cumulative_trapezoid only.

Verifier: The KPM route of set_average_filling imports scipy.integrate.cumtrapz, which scipy removed in 1.14. The route is taken by itself above algebra.maxsize orbitals. With scipy 1.18.0, geometry.chain().get_hamiltonian(has_spin=False).set_filling(0.3, mode='KPM', nk=20) raises ImportError: cannot import name 'cumtrapz' from 'scipy.integrate'. The agent did not run the fixed energy window of [-5,5], the agent only read it.

Repair proposed: Route the KPM case to kpmtk.densitymatrix_kpm.get_fermi4filling_kpm (line 729), which takes the window from the spectrum, and shift by that Fermi level. Renaming the import to cumulative_trapezoid alone keeps the fixed window.

## 37. bug, crash: `classicalspin.py` (add_tensor_2d stores complex tensors, energy and minimize_energy raise)

Status (`leaves-7`): confirmed by the verifier; the finder marked it reproduced. Area `leaves`, line 255, `rotatez, add_tensor_2d`.

rotatez builds its matrix with dtype complex128, and add_tensor_2d stores m@R, so every tensor added with add_tensor_2d is complex, also for vspiral=[0,0]. sm.j becomes complex, and energy() fails in float() of the jax result, and so does minimize_energy. With the real part taken by hand the energy equals the one of add_heisenberg to all digits, so the dtype is the only defect. add_tensor_2d has no test.

Case: g = geometry.square_lattice().get_supercell(2); fun = lambda r1,r2: np.identity(3) if abs(norm(r1-r2)-1)<1e-3 else np.zeros((3,3)); sm = classicalspin.SpinModel(g); sm.add_tensor_2d(fun, ncells=1); sm.energy(); sm.minimize_energy(tries=1, verbose=False)

Measured: sm.j.dtype complex128; both calls raise TypeError: float() argument must be a string or a real number, not 'complex'.

Oracle: With sm.j = sm.j.real, the energy at random angles is 1.8546827624737492, the same as SpinModel(g).add_heisenberg(Jij=[1.]); the minimized add_heisenberg model gives -4 per spin, the Neel energy.

Verifier: rotatez builds a complex128 matrix, so add_tensor_2d stores complex tensors, and energy() fails in float(). square_lattice().get_supercell(2), identity tensor at distance 1, add_tensor_2d(fun,ncells=1). sm.j.dtype is complex128 and sm.energy() raises TypeError: float() argument must be a string or a real number, not 'complex'. With sm.j = sm.j.real, at random angles (seed 3), the energy is 5.044934242242034, against 5.044934242242033 for add_heisenberg(Jij=[1.]) at the same angles.

Repair proposed: Build rotatez as a real matrix, np.zeros((3,3)).

Related record: none (open_items.md item 21 records only the cost of add_tensor and add_tensor_2d)

## 38. bug, crash: `chitk/chiAB.py` (chiAB_q(imode="adaptive") raises ImportError, and its integrator default would leave it 90% off)

Status (`backends-2`): confirmed by the verifier; the finder marked it reproduced. Area `backends`, line 346, `chiAB_q`.

The adaptive branch of chiAB_q does `from . import integration` inside the chitk package, but integration.py lives in the package root. So every call with imode="adaptive" raises ImportError before the dimensionality branch, in 0D, 1D and 2D (run in 1D, the others by reading). The import has been there since 88f44ba0. Once the import points to pyqula.integration, the branch calls integrate_matrix with its default eps=0.1, an absolute tolerance on a response of order 0.5. The whole-interval Simpson rule then accepts after 5 integrand evaluations and the response is wrong by almost its own size.

Case: h = geometry.chain().get_hamiltonian(); h.add_onsite(0.3); chiAB_q(h, energies=np.array([0.,0.5,1.]), q=[0.3,0.,0.], delta=0.1, T=0.05, imode="adaptive"). Oracle: the same call with imode="mesh", nk=4000.

Measured: ImportError: cannot import name 'integration' from 'pyqula.chitk'. With pyqula.chitk.integration set to pyqula.integration: eps=0.1 (the default) takes 5 integrand evaluations and is 0.496 off on a response of size 0.552; eps=1e-3 takes 93 evaluations and is 9.7e-5 off; eps=1e-6 takes 469 and is 2.0e-8 off.

Oracle: chiAB_q with imode="mesh" at nk=4000

Verifier: The adaptive branch does `from . import integration` inside chitk, but integration.py is in the package root. With the import patched, the default eps=0.1 of integrate_matrix stops far too early. This is the same defect as chi-3 of this sweep. chain, add_onsite(0.3), chiAB_q at energies [0,0.5,1], q=0.3, delta=0.1, T=0.05, imode='adaptive': ImportError: cannot import name 'integration' from 'pyqula.chitk'. With pyqula.chitk.integration set to pyqula.integration, the adaptive result differs from imode='mesh' at nk=4000 by 0.496, on a response of size 0.552. Mesh nk=2000 and nk=4000 agree to 2.5e-10.

Repair proposed: `from .. import integration`, and hand the integrator a tolerance tied to the accuracy asked for (a keyword with a tight default, relative to the scale of the response). In 1D integrate_matrix_panels avoids the early stop of the whole-interval rule on a periodic integrand. If the mode is not wanted, refuse it with the accepted values instead.

Related record: none (gpu_rpa_spin_response.md only notes that the GPU route refuses imode="adaptive")

## 39. bug, silent misuse: `kondotk/spinonspectrum.py` (The Kondo tunneling spectrum takes the spinon occupations at the electrode T, not at the temperature of the converged spinon loop)

Status (`kondo-anderson-2`): confirmed by the verifier; the finder marked it reproduced. Area `kondo-anderson`, line 321, `kondo_spectrum (SpinonHamiltonian.get_kondo_spectrum)`.

kondo_spectrum computes the second- and third-order tunneling spectrum from the occupied and empty local spectral matrices of the spinons of a converged SpinonHamiltonian. Their occupations are Fermi functions at Ts, and Ts=None becomes T, the electrode temperature (default 0.01). It never reads h.temperature, which the spinon loop stores (1e-7 by default, or the T= of the loop). So the default call puts on the spinon levels thermal occupations that the converged state does not have. This goes against rule 3 of 1 December 2026: a consumer of a converged state takes the T and the occupations of the loop. It also differs from its sibling, the spinon spin correlator of the Anderson lattice (kondotk/spinonchi.py, get_moment_spinchi), which takes the T of the loop by default. The difference is large on a gapped spinon state at a loop temperature comparable to the gap.

Case: g = geometry.triangular_lattice(); h2 = SpinonHamiltonian(g).get_mean_field_hamiltonian(J1=1.0, nk=12, decoupling='bond', T=0.05), so h2.temperature = 0.05; then h2.get_kondo_spectrum([0, 0.02, 0.05, 0.1, 0.2], T=0.01, nk=12, order=2 or 3), compared with the same call with Ts=h2.temperature.

Measured: order=2, default (Ts = T = 0.01): dI/dV = 0, 0, 0, 0, 1e-5. With Ts = 0.05, the loop temperature: 0.0188, 0.0188, 0.0188, 0.0188, 0.0189. order=3, default: 0, 0, 0, 0, 1e-5. With the loop temperature: 0.0220, 0.0219, 0.0217, 0.0215, 0.0215.

Oracle: Rule 3 of the maintainer (inherit T and occupations from the converged state), and temperaturetk.defaults.mean_field_temperature, which kondotk/spinonchi.py and the dressed spin responses already follow.

Verifier: The numbers reproduce, and the default is exactly Ts = T, never h.temperature. It is not silent: the docstring says 'Ts ... T when not given', the user guide (pseudofermions page) says 'equal to T by default; use the temperature of the mean-field loop', and the test helper of the Kondo spectrum takes the same default. The routine dates from 12 November, before the rule of 1 December that a consumer of a converged state takes the temperature of the loop. The later sibling, the spinon spin correlator of kondotk/spinonchi.py, does take h.temperature by default, and no record exempts the tunneling spectrum. So the guide asks the user to do by hand what the rule makes automatic. Not recorded in future_development. geometry.triangular_lattice(), SpinonHamiltonian, get_mean_field_hamiltonian(J1=1.0, nk=12, decoupling='bond', T=0.05): h.temperature = 0.05, smallest spinon level on the k-path 0.033. get_kondo_spectrum([0, 0.02, 0.05, 0.1, 0.2], T=0.01, nk=12), site 0: order 2 default 0, 0, 0, 0, 1e-5, equal to the call with Ts=0.01 to 0.0; with Ts=0.05: 0.0188, 0.0188, 0.0188, 0.0188, 0.0189. Order 3 default 0, 0, 0, 0, 1e-5; with Ts=0.05: 0.0220, 0.0219, 0.0217, 0.0215, 0.0215. A loop run with its default temperature stores h.temperature = 1e-7. Severity by the verifier: minor (documented default, a missed case of the inherit rule).

Repair proposed: In kondo_spectrum, replace 'if Ts is None: Ts = T' with 'Ts = mean_field_temperature(h, Ts, T)' from temperaturetk.defaults. That takes h.temperature when the Hamiltonian comes from a loop, and T otherwise. Update the docstring of get_kondo_spectrum to match. Verifier's note: The loop default is T = 1e-7, so with the proposed line every default call on a default loop takes cold spinons under electrodes at T = 0.01. That changes the numbers of the guide and of the tests that rely on Ts = T, so it is a breaking change of a documented default and the maintainer should see it. The docstring and the sentence of the guide change with it. spinonchi.py reads h.temperature directly; either that or mean_field_temperature(h, Ts, T) gives the same value.

Related record: none (kondo_tunneling.md and spinon_response.md do not discuss the default of Ts)

## 40. bug, silent misuse: `bsetk/interaction.py` (An interaction V= smaller than the spin-orbital basis is silently put on the first orbitals)

Status (`bse-1`): confirmed by the verifier; the finder marked it reproduced. Area `bse`, line 74, `bare_interaction`.

bare_interaction takes an explicit V at face value and never compares the size of its matrices with the number of orbitals of h. For a real-space dictionary the dense BSE goes through the low-rank factorization (factorize._exchange_factors and _direct_factors), which reads the indices of the nonzero entries of each matrix as spin-orbital indices of h. A 2x2 matrix written over the two sites of a spinful cell therefore lands on spin-orbitals 0 and 1, the up and down states of site 0, and the BSE returns energies with no warning. The same V makes the iterative solver and the default method="kpm" of exciton_kdos_bands and exciton_structure_factor die in ConvolutionKernel with a reshape error that names nothing, an oversized V dies with an IndexError, and only the screened route refuses it with a message about the shape (charge_channel). The magnon route crashes on such a V in a matmul or refuses it through check_su2, so the silent wrong number is on the exciton side: BSE dense (full and Tamm-Dancoff), exciton_energies, exciton_bands, and the dense spectral maps.

Case: g = geometry.chain().get_supercell(2); g.get_sublattice(); h = g.get_hamiltonian() (spinful, 4 spin-orbitals); h.add_onsite(1.0*np.array(g.sublattice)); V2 = {(0,0,0): [[0,1],[1,0]], (1,0,0): [[0,0],[1,0]], (-1,0,0): [[0,1],[0,0]]}, the V1=1 bond written over the two sites; BSE(h, V=V2, Q=[0.3,0,0], nk=6, tda=False).energies

Measured: Lowest excitons 2.64735, 2.64735, 2.66916, identical (max diff 0.0) to the same numbers placed on spin-orbitals 0 and 1 only. Tamm-Dancoff gives 2.64871; exciton_kdos_bands(method="dense") runs; solver="iterative" and method="kpm" raise "cannot reshape array of size 24 into shape (6,16)"; screening="rpa" raises the shape message of charge_channel; an 8x8 V raises IndexError.

Oracle: The package's own constructor density_interaction(h, V1=1.0), which equals V2 expanded over the spin of each site (max diff 0.0), gives the intended lowest exciton 2.15407 (three-fold).

Verifier: The agent read bare_interaction: an explicit V is converted and returned with no comparison against the number of spin-orbitals of h. The agent reproduced the wrong number with its own model and V. A 2x2 matrix written over the two sites of a spinful cell is used as the same numbers on spin-orbitals 0 and 1, the up and down states of site 0, and the dense BSE returns energies. A plain 2x2 matrix and a 3x3 matrix also run. Only the screened route refuses, in charge_channel, with a message about the shape. The docstring says that the indices run over the spin-orbitals, so a smaller matrix is a wrong input and not a convention, and the tests of tests/bse always pass a full-size V. Nothing in the records limits the refusal to the screened route. Spinful honeycomb cell (4 spin-orbitals), add_sublattice_imbalance(1.0), BSE(h, V=V, Q=[0.21,0.13,0], nk=4), 64 pairs, full problem. No interaction: lowest 2.444686. V = {(0,0,0): [[0,1.2],[1.2,0]]} over the two sites: lowest 2.431110 (three-fold), then 2.453637. The same numbers placed at entries [0,1] and [1,0] of a 4x4 matrix: identical, maximum difference 0.0. The intended interaction, the 2x2 matrix expanded over the spin of each site (Kronecker product with ones((2,2))): lowest 2.275579, then 2.280244 (three-fold), so the silent result is off by up to 0.173. Tamm-Dancoff with the 2x2 V runs (2.431621), h.get_exciton_energies runs (2.431110), a plain 2x2 matrix runs, a 3x3 matrix runs (2.279086). solver='iterative' raises 'cannot reshape array of size 64 into shape (16,16)', an 8x8 V raises IndexError, screening='rpa' raises the ValueError of the charge channel. Severity by the verifier: silent-misuse.

Repair proposed: In interaction.bare_interaction, which every route passes through (interaction_channels included), check that every matrix of V and of h.V is norb x norb with norb = h.intra.shape[0], and raise a ValueError that names the expected spin-orbital dimension and points to density_interaction for a site-basis interaction on a spinful Hamiltonian. Verifier's note: The check belongs in bare_interaction after V2dict, on the explicit branch, for a dict, a MultiHopping and a plain matrix alike: every matrix square of size h.intra.shape[0]. A tabulated interaction (the early return on .at) is not touched.

## 41. bug, silent misuse: `topologytk/qgt.py` (In a metal the QGT routines silently use the bands below zero at Gamma, although their docstring promises an error)

Status (`topology-5`): confirmed by the verifier; the finder marked it reproduced. Area `topology`, line 375, `_resolve_occ_idxs`.

With occ_idxs=None the QGT routines fix the subspace once, from the bands below zero at the first k-point (Gamma for a mesh). The docstring of _resolve_occ_idxs says that a change of the number of occupied bands across the mesh then raises through the degeneracy check. That is true only when two bands touch. When zero energy cuts an isolated band nothing is degenerate, so no error is raised. chern_from_qgt then returns the Chern number of the bands that are below zero at Gamma, and quantum_geometric_tensor_mesh and _path return their tensor, for a metal. It is not a wrong Chern number of an insulator, but a refusal that the docstring promises and that never fires.

Case: h=geometry.honeycomb_lattice().get_hamiltonian(has_spin=False); h.add_haldane(0.1); h.add_onsite(0.8), so the lower band runs from -2.2 to +0.35 and zero energy cuts it. topology.chern_from_qgt(h,nk=12); topology.quantum_geometric_tensor_mesh(h,nk=6).

Measured: chern_from_qgt returns 1.00691 with no error. quantum_geometric_tensor_mesh returns with no error.

Oracle: The Fermi-sea Hall conductivity h.get_anomalous_hall_conductivity(nk=48) = 0.45293, h.get_chern(nk=12) = 0.36572 (not an integer, a metal), and the ValueError the docstring of _resolve_occ_idxs promises.

Verifier: _resolve_occ_idxs fixes the subspace from the bands below zero at the first k-point, and its docstring says a change of the occupied count over the mesh then raises through the degeneracy check. That check in _qgt_batch only compares the energies of the chosen bands with the others, so an isolated band cut by zero passes. The guide (quantum-geometry.md) says the default is the bands with E<0 'as in h.get_chern()', and h.get_chern on the same metal returns 0.366, so the two do not treat the metal alike. No record covers it; the metal policy of topological_invariants.md is about the Bott index and the Chern routes. The result is the Chern number of the band, right for that subspace, so silent-misuse is the right level. Honeycomb, has_spin=False, add_haldane(0.1), add_onsite(0.8). On the 12x12 mesh the lower band runs from -2.20 to +0.35, above zero at 14 of 144 k-points, and the upper band from 1.25 to 3.80. topology.chern_from_qgt(h,nk=12) = 1.00691 with no error; quantum_geometric_tensor_mesh(h,nk=6) returns with no error; h.get_chern(nk=12) = 0.36572.

Repair proposed: When occ_idxs is resolved by default, check after the batched diagonalization in _qgt_batch that every energy of the subspace is below zero and every other one above it, at every k, and raise naming the k-point and saying that the Fermi level crosses a band.

Related record: none. bug_audit_2.md #57 is about batching the diagonalization, not about the default subspace.

## 42. bug, silent misuse: `embeddingtk/didv.py` (The dI/dV and kappa maps of an Embedding built with nsuper ignore the defect supercell)

Status (`green-embedding-transport-4`): confirmed by the verifier; the finder marked it reproduced. Area `green-embedding-transport`, line 26, `get_didv, get_didv_single (and embeddingtk/kappa.py get_kappa, lines 51 and 53)`.

Embedding(h, m=ms, nsuper=n) takes ms as the onsite matrix of a supercell of n cells. Its Green's function is that of the supercell (embedding._embedded_cell), and get_ldos builds its geometry from it (ldos.embedded_geometry). get_didv_all, get_didv and get_kappa build the probe Hamiltonian and the geometry from self.H, the primitive cell (didv.py lines 26, 28, 53, 55). So the map has the sites of the primitive cell, its values come from the first blocks of the supercell Green's function, and a site index inside the supercell raises.

Case: h = geometry.chain().get_hamiltonian(has_spin=False); ms = h.get_supercell(3).get_dense().intra with ms[1,1] += 2.0; eb = embedding.Embedding(h, m=ms, nsuper=3); eb.get_didv_all(T=0.3, energy=0.3, delta=1e-2, write=False) and eb.get_didv(T=0.3, energy=0.3, delta=1e-2, i=1, write=False). Reference: hm = h.copy(); hm.add_onsite(2.0); embedding.Embedding(h, m=hm).get_didv_all(T=0.3, energy=0.3, delta=1e-2, nsuper=3, write=False).

Measured: get_didv_all returns one site, x=[0.], with dI/dV [0.216181], the value of a pristine neighbour, at the position of the defect. The reference gives x=[-1, 0, 1] and [0.216181, 0.086510, 0.216181]. get_didv(i=1), on the defect, raises IndexError (site index out of range: 1). get_ldos of the same object gives three sites, [0.211648, 0.079878, 0.211648], equal to its reference.

Oracle: The same defect given as a primitive-cell defect with an outer nsuper=3, and get_ldos of the same object.

Verifier: embeddingtk/didv.get_didv, get_didv_single and kappa.get_kappa take the geometry and the probe Hamiltonian from self.H, the primitive cell, while the Green's function is that of the supercell of the Embedding. bug_audit_9.md finding 77 repaired only the normal sample of get_kappa. Spinless chain, m the onsite matrix of 3 cells with +2.0 on the middle site, Embedding(h, m=ms, nsuper=3), T=0.3, energy=0.3, delta=1e-2. get_didv_all returns one site at x=0 with 0.216181. The same defect as a primitive-cell defect with an outer nsuper=3 gives x=[-1,0,1] and [0.216181, 0.086510, 0.216181]. So the value shown at the position of the defect is that of a pristine neighbour. get_didv(i=1) raises IndexError (site index out of range: 1). get_ldos of the same object gives three sites, [0.214205, 0.079633, 0.214205], equal to -Im G_ii/pi of its Green's function and to the reference. get_kappa returns one site too.

Repair proposed: Build lp.H and the geometry from ldos.embedded_hamiltonian(self, nsuper) and ldos.embedded_geometry(self, nsuper) in get_didv, get_didv_single and kappa.get_kappa, the cell that get_gf returns. Verifier's note: The suggested fix is right.

Related record: bug_audit_9.md finding 77 repaired the normal sample of get_kappa, and normal_embedding reads self.nsuper since then. The probe Hamiltonian and the geometry of the maps are not recorded.

## 43. bug, silent misuse: `spectrum.py` (spectrum.selected_bands2d gives operator values that depend on the eigh basis inside a degenerate level)

Status (`operators-spectra-5`): confirmed by the verifier; the finder marked it reproduced. Area `operators-spectra`, line 80, `selected_bands2d (also exported as spectrum.get_bands)`.

Since 5 December 2026 get_bands rotates every degenerate level to the basis its operators fix (operatortk.degenerate.resolve). So a value there does not depend on the basis the diagonalization returns. selected_bands2d takes the eigenvectors as eigh returns them. It is also exported as spectrum.get_bands, and examples/2d/spiral_texture_reciprocal_space uses it. On a spin doublet it gives sx=0, where get_bands gives +1 and -1.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=True); spectrum.selected_bands2d(h,nindex=[-1,1],nk=4,operator="sx",write=False); h.get_bands(kpath=[[0.1,0.2,0.]],operator="sx",write=False)

Measured: selected_bands2d: <sx> = 0 at all 16 kpoints, for both bands.

Oracle: get_bands, which diagonalizes sx inside each doublet and gives -1, 1, -1, 1. This is the degenerate perturbation theory choice the maintainer made.

Verifier: selected_bands2d takes the eigenvectors as the diagonalization returns them and calls op.braket, with no degenerate.resolve. degenerate_operators.md lists the routes that resolve a level and this one is not in the list. It has one example caller. Spinful honeycomb, no spin terms. selected_bands2d(nindex=[-1,1], nk=4, operator="sx") gives <sx> = 0 at all 16 k-points for both bands. get_bands at k=[0.1,0.2,0] gives [-1,1,-1,1]. With an exchange of 1e-9 along x, selected_bands2d gives 1 at every k-point for the band -1, so the value depends on the basis of the doublet. Severity by the verifier: minor.

Repair proposed: Call degenerate.resolve(operator,evals,waves,k=ks[ik]) on the eigenvectors of each kpoint, before they are split into positive and negative energies. Use the list semantics of get_bands, where the first operator fixes the basis. Verifier's note: The suggested fix is right. This is a legacy route, so removing it in favour of get_bands is the other option.

Related record: none (degenerate_operators.md lists the routes that resolve levels and does not name selected_bands2d)

## 44. bug, silent misuse: `operatortk/registry.py` (h.get_operator("interface",fun=...) ignores fun, and valley_upper and valley_lower ignore delta)

Status (`operators-spectra-6`): confirmed by the verifier; the finder marked it reproduced. Area `operators-spectra`, line 44, `_operators (entries interface, valley_upper, valley_lower)`.

The registry entries are meant to forward the keywords their builder accepts. The interface entry calls operators.get_interface(h) and drops fun, which get_interface accepts. So a window the user chose is replaced by the default one, |y|<2 in 1D or |z|<2 in 2D, with no message. By reading, valley_upper and valley_lower call get_valley_layer(h,n=...) and drop delta, which get_valley_layer forwards to get_valley.

Case: g = geometry.honeycomb_zigzag_ribbon(3); h0 = g.get_hamiltonian(has_spin=False); h0.get_operator("interface"); h0.get_operator("interface",fun=lambda r: 7.0); operators.get_interface(h0,fun=lambda r: 7.0)

Measured: Both get_operator calls give the diagonal [0,0,0,0,1,1,1,1,0,0,0,0].

Oracle: operators.get_interface(h0,fun=lambda r: 7.0) gives 7 on every site.

Verifier: The registry entries "interface", "valley_upper" and "valley_lower" call their builders without **kw, so fun= and delta= are dropped with no message. The builders accept them. Zigzag ribbon of width 3, spinless: get_operator("interface") and get_operator("interface", fun=lambda r: 7.0) both give the diagonal [0,0,0,0,1,1,1,1,0,0,0,0], and operators.get_interface(h, fun=lambda r: 7.0) gives 7 on every site. AB bilayer, spinless, a state on the upper layer at k=[0.31,0.17,0]: valley_upper gives -0.64692 by default and also with delta=0.5 through the registry, and operators.get_valley_layer(h, n=-1, delta=0.5) gives -0.56405. Severity by the verifier: minor.

Repair proposed: "interface": lambda h,**kw: operators.get_interface(h,**kw), and the same **kw for valley_upper and valley_lower. Verifier's note: The suggested fix is right.

## 45. bug, silent misuse: `geometry.py` (Geometry.shift(r0) does not move a periodic geometry: fractional2real recenters it afterwards)

Status (`geometry-builders-5`): confirmed by the verifier; the finder marked it reproduced. Area `geometry-builders`, line 193.

Geometry.shift subtracts r0 from every position, wraps the positions into the cell with get_fractional(center=True) and calls fractional2real. But fractional2real (geometrytk/fractional.py, last line) calls self.center(), which puts the center of mass back at the origin. So on a periodic geometry the net translation is lost, and only the wrapping of the sites changes. The docstring promises that every position becomes r-r0. A position-dependent term added after the shift (a potential centered at the origin, a moire modulation, a profile) is then put at the wrong place. In the repository decorated_triangular(mode="th") and examples/2d/tbg_frustrated call shift; decorated_triangular ends with a site at the origin only by accident of the wrapping.

Case: g = geometry.honeycomb_lattice(); g.shift(np.array([0.3,0.1,0.])); compare g.r with the positions before. Also g.shift(np.array([1.2,0.4,0.])).

Measured: Before: [[-0.5,0,0],[0.5,0,0]]. After shift([0.3,0.1,0]): [[-0.5,0,0],[0.5,0,0]], unchanged. The positions just before fractional2real are the shifted ones, [[-0.8,-0.1,0],[0.2,-0.1,0]], and fractional2real recenters them. shift([1.2,0.4,0]) gives [[0.25,0.433,0],[-0.25,-0.433,0]], a rewrapped pair with its center of mass at 0.

Oracle: The docstring of shift: every position r becomes r-r0, wrapped into the cell: [[-0.8,-0.1,0],[0.2,-0.1,0]] for the first case.

Verifier: Geometry.shift subtracts r0 and wraps the sites, but fractional2real ends with self.center(), which removes the translation again. The docstring promises r -> r-r0. No test asserts the recentering: tests use sculpt.shift, a different function, and internal_consistency.md only checks that g.shift returns None. g = honeycomb_lattice(), positions [[-0.5,0],[0.5,0]]. After g.shift([0.3,0.1,0]) the positions are [[-0.5,6e-17],[0.5,-7e-17]], unchanged, where the docstring gives [[-0.8,-0.1],[0.2,-0.1]]. After g.shift([1.2,0.4,0]) they are [[0.25,0.433],[-0.25,-0.433]], a rewrapped pair centered at the origin.

Repair proposed: In Geometry.shift, rebuild the real positions from the wrapped fractional ones without the center() (for example frac_r times the lattice vectors, done inline), or give fractional2real a center=False switch used here. films.py and ribbon.py call fractional2real too, so the default of fractional2real should not change without checking them.

## 46. bug, silent misuse: `qpitk/ldosmap.py` (Real-space impurity QPI sums the hole part of a Nambu Hamiltonian, the T-matrix QPI does not)

Status (`leaves-8`): confirmed by the verifier; the finder marked it reproduced. Area `leaves`, line 92, `real_space_ldos (get_qpi_impurity)`.

real_space_ldos resums the LDOS with full2profile, which adds the four Nambu components of a site. For a Bogoliubov-de Gennes h the map of get_qpi_impurity is then rho(E)+rho(-E), symmetric in energy. The T-matrix QPI (get_qpi with mode tmatrix or born) weights the components with tmatrix.electron_weights and keeps only the electron part, which its docstring calls what STM measures. So the two QPI routes give different maps for the same Nambu h, with no word in the docstring of get_qpi_impurity. h.get_ldos also sums the whole Nambu site (0.702 against 0.476 in the normal state at E=0.5, nk=20, delta=0.1), so the real-space route follows the default LDOS convention of the package, and what disagrees is the pair of QPI routes.

Case: g = geometry.square_lattice(); hn = g.get_hamiltonian(); hn.add_onsite(0.4); hb = hn.copy(); hb.setup_nambu_spinor() (zero pairing); for h in (hn, hb): real_space_ldos(build_impurity_hamiltonian(h,4,[{"index":0,"onsite":1.0}]),[0.5,-0.5],delta=0.1,num_waves=200,nk=1)

Measured: Nambu, site 0: 0.3068 at E=+0.5 and at E=-0.5.

Oracle: The same physical state without Nambu: 0.279 at E=+0.5 and 0.0278 at E=-0.5. The Nambu value is their sum. The electron-only weight of the T-matrix route would give 0.279.

Verifier: real_space_ldos resums all Nambu components with full2profile. The T-matrix route uses electron_weights, and qpi.md says only the electron part enters for a superconductor, but only in the T-matrix section. Nothing in the docs says which convention get_qpi_impurity uses. So the two QPI routes disagree silently for a Nambu h. square_lattice(), spinful, add_onsite(0.4); build_impurity_hamiltonian(h,4,[{index:0,onsite:1.0}]); real_space_ldos at E=+-0.5, delta=0.1, num_waves=200, nk=1. Normal state, site 0: 0.279019 at +0.5 and 0.027808 at -0.5. After setup_nambu_spinor() with zero pairing: 0.306827 at both energies, which is 0.279019+0.027808.

Repair proposed: Weight the components with tmatrix.electron_weights(h) before full2profile in real_space_ldos, so both QPI routes use the electron LDOS, or choose one convention for both and say it in both docstrings.

## 47. bug, silent misuse: `parallel.py` (parallel.set_enabled(False) clamps numba only in the calling thread, so the threaded AAA lead builds still run parallel kernels at the full thread count)

Status (`backends-3`): confirmed by the verifier; the finder marked it reproduced. Area `backends`, line 39, `set_num_threads / set_enabled, reached from keldyshtk.current.build_selfenergy_aaa`.

numba.set_num_threads is thread local: a new Python thread starts at the launch default. parallel.set_num_threads() clamps only the thread that calls it, and nothing calls it in the two ThreadPoolExecutor threads that build_selfenergy_aaa starts for the two leads. Both threads enter the prange decimation kernel green_renormalization_jit_batch_core with every numba thread, under set_enabled(False), which promises a strictly serial package, and equally with parallel.numba_cores set. The _batch_lock of greentk/rg.py keeps the two threads out of the kernel at the same time but does not set their thread count.

Case: h1 = geometry.chain().get_hamiltonian(); h1.setup_nambu_spinor(); h1.add_swave(0.1); h2 = geometry.chain().get_hamiltonian(); h2.add_onsite(0.2); h2.setup_nambu_spinor(); h2.add_swave(0.3); ht = heterostructures.build(h1,h2); parallel.set_enabled(False); keldyshtk.current.build_selfenergy_aaa(ht, 0.2, 2, delta=1e-2), with greentk.rg.green_renormalization_jit_batch_core wrapped to record threading.current_thread().name and numba.get_num_threads().

Measured: MainThread entered the kernel with 1 numba thread; ThreadPoolExecutor-0_0 and ThreadPoolExecutor-0_1 entered it with 2, the default of the run (NUMBA_NUM_THREADS=2). The two leads were built independently (out[0] is not out[1]).

Oracle: the set_enabled docstring and parallel.py's comment: disabled means numba threads clamped to 1 everywhere

Verifier: numba.set_num_threads is local to the thread that calls it. parallel.set_enabled(False) clamps only the calling thread, and the two ThreadPoolExecutor threads of build_selfenergy_aaa enter the prange decimation kernel at the launch thread count. bug_audit_6.md and gpu_kpm_mean_field.md record different layers. After parallel.set_enabled(False), numba.get_num_threads() is 1 in the main thread and 2 in a fresh threading.Thread (launch default 2). With the s-wave chain heterostructure of the finder and build_selfenergy_aaa(ht,0.2,2,delta=1e-2), a spy on green_renormalization_jit_batch_core records ('MainThread',1), ('ThreadPoolExecutor-0_0',2) and ('ThreadPoolExecutor-0_1',2).

Repair proposed: Call parallel.set_num_threads() at the start of build_one in build_selfenergy_aaa (or as the initializer of the ThreadPoolExecutor); more robustly, call it inside green_renormalization_jit_batch under _batch_lock, so any thread that enters the parallel kernel takes the package setting. Running the two builds serially when parallel.enabled is False also works.

Related record: none. numba_workqueue_not_threadsafe and greentk/rg.py's _batch_lock are about entering the kernel from two threads at once, not about the thread count; gpu_kpm_mean_field.md records that XLA's own threads ignore set_enabled, a different layer.

## 48. bug, silent misuse: `parallel.py` (parallel.set_enabled(True) leaves numba on one thread for the rest of the process)

Status (`backends-4`): confirmed by the verifier; the finder marked it reproduced. Area `backends`, line 54, `set_enabled`.

set_enabled(False) calls set_num_threads(), which sets numba to 1 thread. set_enabled(True) calls set_num_threads() again, which in the main process does nothing when numba_cores is None, so numba stays at 1 thread and every prange kernel of the package runs serially from then on. The docstring says re-enabling lifts the restriction; CLAUDE.md documents only that the process pool is not restarted. The same path clamps BLAS with threadpoolctl.threadpool_limits(1) and never restores it (by reading; The agent did not print the BLAS count before disabling). tests/parallel/test_parallel_switch.py restores numba.set_num_threads by hand in its finally clause, which hides this.

Case: numba.get_num_threads(); parallel.set_enabled(False); numba.get_num_threads(); parallel.set_enabled(True); numba.get_num_threads()

Measured: 2, then 1, then 1 (expected 2 after re-enabling).

Oracle: the set_enabled docstring: re-enabling lifts the restriction

Verifier: set_enabled(True) calls set_num_threads(), which does nothing in the main process when numba_cores is None, so numba stays at the 1 thread set when it was disabled. The docstring says re-enabling lifts the restriction. The agent did not check the BLAS clamp. numba.get_num_threads() is 2 at the start, 1 after parallel.set_enabled(False), and still 1 after parallel.set_enabled(True).

Repair proposed: When disabling, keep numba.get_num_threads() and the threadpool_limits object; when enabling, call numba.set_num_threads(numba_cores or the saved count, else numba.config.NUMBA_NUM_THREADS) and the limiter's restore_original_limits().

Related record: none; CLAUDE.md records that set_enabled(True) does not restore a previous cores count of the process pool, which is a different thing

## 49. bug, minor: `scftk/broydenmixing.py` (The unpredicted step of the multisecant Broyden phase has the wrong sign)

Status (`scf-core-3`): confirmed by the verifier; the finder marked it reproduced. Area `scf-core`, line 245, `broyden_mixing_solve`.

The residual is g = F(x) - x. The warm-up (line 165) and the seed step (line 180) both move by x + lam*g, and the restart does the same. The multisecant phase takes x_new = x + u + p with u = -sigma*(I - Y A) g. In the limit with no secant pair (the fallback at line 232, unpred_dir = g, p = 0) this is x - sigma*g, a step away from the fixed point of any contraction. The inverse Jacobian of x - F(x) is close to -1 in the directions the memory does not span, so the unpredicted part should be +sigma*(I - Y A) g. The predicted part p = -S A g carries the convergence inside the span of the last m=8 steps. Outside it, every step pushes the residual the wrong way by sigma, so on long vectors the solver stalls or needs more evaluations. The fixed point is the same; the cost and the convergence are not.

Case: broyden_mixing_solve(F, zeros(200), tol=1e-10, maxiter=3000) with F(x) = A x + b, A = Q diag(lam) Q^T, Q from the QR of a normal random matrix (numpy default_rng seed 0, 1 or 2), lam uniform in [-0.5,0.5], [-0.9,0.9], [0,0.95] or [-3,0.5]; F(x) = tanh(A x + b) in 100 dimensions. Against a copy of the function with line 245 written as u = +sigma*unpred_dir. Mean fields: meanfield.Vinteraction(..., solver='broyden_mixing') on a 0D 10-site chain (geometry.chain().get_supercell(10), set_finite, spinful, onsite 0.2 sin(1.3 x)) with U=2.5, V1=0.5, filling=0.5, nk=1, tol=1e-8 and a random guess (np.random.seed 1 and 2), and on the honeycomb AF (U=3), honeycomb CDW (V1=2, spinless), square s-wave (U=-2, filling 0.3, Nambu), honeycomb 2x2 (U=3) and square 2x2 (V1=2, spinless).

Measured: Linear map, eigenvalues in [-0.5,0.5]: 3001 evaluations without convergence (seeds 0 and 2) and 125 (seed 1), against 68, 59 and 67 with the sign flipped. Eigenvalues in [-0.9,0.9]: 302, 3001 and 3001 against 145, 170 and 155. Eigenvalues in [0,0.95]: 294, 302 and 321 against 250, 230 and 257. Eigenvalues in [-3,0.5]: identical counts. Tanh map, seed 1: 3001 without convergence against 301. Mean fields: the 0D chain takes 119 and 93 iterations against 66 and 71, with the same energy to 1e-9. The five periodic cases take identical counts both ways, since there the warm-up does most of the work.

Oracle: The limit with no secant memory, where the step must reduce to the damped Pratt (linear-mixing) step x + sigma*g that the function itself uses in its warm-up and its seed step. A second check is the flipped sign: it converges on every case where the repository version stalls, to the same fixed point.

Verifier: With g = F(x) - x the Newton step is x - J^-1 g with J = F' - 1, and the multisecant step x - H0 (I - Y A) g - S A g needs H0 close to J^-1, which is about -1 for a contraction. So the part outside the span of the memory must be +sigma (I - Y A) g, and the code takes -sigma. In the fallback with no secant pair the step is x - sigma g, the opposite of the warm-up and seed steps x + lam g of the same function. Line 245 is the equation of arXiv:0801.3098 as printed (u_n = -sigma_n (I - Y A) g_n with H_0 = sigma I, read in the TeX source); the same paper writes the Newton step as rho - (J - I)^-1 g and the Pratt step as rho + lambda g, so the printed sign is not consistent with them. The fixed point does not change, only the number of evaluations and the stalls. mean_field_survey.md records one case where the jax broyden_mixing does not converge in 4000, but no record names the sign. Repository function against a copy with only line 245 changed to u = sigma*unpred_dir. Linear maps F(x) = A x + b in 200 dimensions, A = Q diag(lam) Q^T, numpy default_rng seeds 11, 12, 13, x0 = 0, tol 1e-10, maxiter 3000, known fixed point (1 - A)^-1 b. Evaluations, repository against flipped: lam in [-0.5,0.5]: 3001 not converged, 108, 97 against 59, 68, 70; lam in [-0.9,0.9]: 292, 269, 3001 not converged against 179, 158, 171; lam in [0,0.95]: 3001 not converged, 315, 345 against 266, 291, 263; lam in [-3,0.5]: 175, 817, 2378 in both. A non-normal A with spectrum in [-0.5,0.5]: 79, 68, 65 against 64, 57, 65. Every converged run reaches the fixed point to 5e-10 or better. The 2-variable test of tests/scf/test_broydenmixing.py takes 11 iterations with either sign, since the memory spans the whole space. Mean field (10-site open chain, onsite 0.2 sin(1.3 x), U=2.5, V1=0.5, filling 0.5, random guess, np.random.seed 1, 2, 3, tol 1e-8): 81, 108, 91 against 91, 87, 66, same energy to 7e-9. So on the mean field the gain is mixed, and the evidence is the algebra and the linear maps. Severity by the verifier: minor.

Repair proposed: Write line 245 as u = sigma*unpred_dir, so that with no memory the step is the Pratt step x + sigma*g. Then rerun the counts of the module docstring (Lieb flake, honeycomb AF and CDW, 3x3 honeycomb AF, the BdG Zeeman case), since the warm-up tolerance and sigma_bar were tuned with the wrong sign. Verifier's note: The repair leaves the literal algorithm box of the paper, so the module header, which calls the box the exact recipe, should say why. The comment of the fallback branch already calls x - sigma g a plain scaled residual step, which it is not. The counts in the module docstring and the choice of warmup_tol and sigma_bar were measured with the present sign and need a rerun; the jax engine calls the same function.

## 50. bug, minor: `multicell.py` (A product of Hamiltonians whose intracell block vanishes raises KeyError (0,0,0))

Status (`core-hamiltonian-7`): confirmed by the verifier; the finder marked it reproduced. Area `core-hamiltonian`, line 100, `set_dictionary (with multihopping.multiply_hopping_dict)`.

h1*h2 goes through MultiHopping.__mul__ and multiply_hopping_dict, which keeps only the nonzero product blocks, then set_dictionary, which reads dd[(0,0,0)] unconditionally. When no product lands on the cell 0, for instance a hopping-only Hamiltonian times an onsite-only one (H times a sublattice or site operator written as a Hamiltonian), the product raises KeyError instead of returning a Hamiltonian with a zero intracell block.

Case: g = geometry.chain(); h1 = g.get_hamiltonian(has_spin=False) (intra 0, hoppings +-1); h2 = 0*h1; h2.add_onsite(1.0); h1*h2

Measured: KeyError((0,0,0)) from multicell.set_dictionary. Expected a Hamiltonian with blocks only at (+-1,0,0), H1(k)H2(k) = 2 cos(2 pi k), 0.618034 at k=0.2.

Oracle: the Bloch product H1(k)H2(k) = 2 cos(2 pi k), computed by hand

Verifier: multiply_hopping_dict keeps only the nonzero blocks of the product, and multicell.set_dictionary reads dd[(0,0,0)] with no test. A product with no block on the cell 0 raises KeyError instead of returning a Hamiltonian with a zero intracell block. bug_audit_9.md repaired the threshold of multiply_hopping_dict, not this. geometry.chain(), spinless: h1 with hoppings to +-1 and zero intracell block, h2 = 0*h1 with add_onsite(1.0). h1*h2 raises KeyError (0,0,0) in multicell.set_dictionary (line 100); h2*h1 raises the same. The expected product is H(k) = 2 cos(2 pi k), 0.618034 at k=0.2. Control: with add_onsite(0.5) on h1 the product works and gives 1.118034 at k=0.2, as expected. Severity by the verifier: minor.

Repair proposed: In set_dictionary use a zero intracell block, of the shape and type of any block of the dictionary, when (0,0,0) is missing, or let multiply_hopping_dict always keep the (0,0,0) key. Verifier's note: A zero block of the shape and type of any block of the dictionary in set_dictionary repairs both orders and every other caller of set_multihopping.

Related record: none (bug_audit_9.md fixed the absolute threshold of multiply_hopping_dict, not this)

## 51. bug, minor: `conductivitytk/shgsimplex.py` (Triangle SHG allocates the weights of the whole term catalogue, 10 GB at 24 bands)

Status (`nonlinear-optics-3`): confirmed by the verifier; the finder marked it candidate. Area `nonlinear-optics`, line 1292, `_fields (called by sigma_triangle and sigma_qtci)`.

_fields allocates W with shape (number of k-points, len(catalogue), number of triplets) in complex128. It does this for every term of _term_catalogue(nb), which holds about 2 nb^3 terms: 897 at 8 bands, 3169 at 12 bands and 26497 at 24 bands. Only then does _prune keep the terms with a nonzero weight and copy them, which kept 65 of 97 terms on the 4-band spinful gapped honeycomb insulator. Take 24 bands, the spinful three-band tetralayer that motivated the SHG work in second_harmonic_generation.md, with the six in-plane triplets of components=None. W then takes 10.4 GB at nk=64 and 41.7 GB at nk=128. Nothing guards this: the batches fill the array until the machine runs out of memory. The coarse 32x32 scan of sigma_qtci calls the same _fields, about 2.6 GB at 24 bands. The size grows as nk^d nb^3, so pruning first saves only about a third for an insulator. A guard is needed in any case.

Case: Any 2D Hamiltonian with 24 bands, h.get_shg_conductivity(integration="triangle", nk=64, components=None, delta=0.02). The formula was checked against W.nbytes on two cells. The first is geometry.honeycomb_lattice().get_hamiltonian(has_spin=False).get_supercell(2) (8 bands), the second geometry.honeycomb_lattice().get_hamiltonian(has_spin=True).get_supercell([3,1]) (12 bands). Both use nk=4, T=1e-3 and the six triplets xxx, xxy, xyy, yxx, yxy, yyy, calling shgsimplex._fields directly.

Measured: W.nbytes equals nk^2 x len(catalogue) x 6 x 16 exactly: 1377792 bytes at 8 bands and 4867584 at 12 bands (nk=4). From the same formula, 24 bands at nk=64 needs 10.42 GB for W alone before _prune, and 12 bands needs 1.25 GB. The 24-band case was not run, since it is beyond the 4 GB cap of this audit.

Oracle: The array shape in the code (np.zeros((len(ks),len(terms),len(trip)))) and the length of _term_catalogue(nb), both evaluated.

Verifier: The agent read _fields, _prune, sigma_triangle and sigma_qtci: W is allocated as (k-points, whole catalogue, triplets) in complex128 before any pruning, and there is no estimate of the bytes and no refusal anywhere on this path. The catalogue has exactly 2 nb^3 - 2 nb^2 + 1 terms. A planar cell with components=None keeps 6 symmetrized triplets (the flat axis is dropped before). So 24 bands at nk=64 asks for 10.4 GB and nk=128 for 41.7 GB. The agent did not run the 24-band case. Not recorded: qtci_shg.md records the memory of the pairs and Taylor clusters at large nk for few bands, and second_harmonic_generation.md quotes 24 bands for the grid only. len(_term_catalogue(nb)) = 9, 97, 897, 3169, 26497 for nb = 2, 4, 8, 12, 24, equal to 2 nb^3 - 2 nb^2 + 1 each time. shgsimplex._fields called directly at nk=5 with the six in-plane triplets: spinless gapped honeycomb 2x2 supercell (8 bands) W.shape (25,897,6), 2152800 bytes; the spinful one (16 bands) W.shape (25,7681,6), 18434400 bytes; both equal k-points x terms x 6 x 16. Terms that the occupations alone allow (max over k of |f_a0 - f_a1| > 1e-12, plus the flat term): 513 of 897 at 8 bands and 4097 of 7681 at 16 bands for the insulators at T=1e-3, 801 of 897 for the strained Haldane metal at T=0.05. In the three cases no term kept by _prune would be dropped by the occupation rule. Severity by the verifier: minor.

Repair proposed: Decide which terms survive before computing any weight. A term whose occupation factor (f_n - f_l, f_l - f_m or f_n - f_m) vanishes at every k is known from the band energies alone. So prune on the occupations, then allocate W only for the kept terms. Estimate the bytes before allocating, and refuse above a budget with the number in the message. For a spin-degenerate model, the one-spin-block route of nonlinear-optics-2 divides the term count by about 7 to 11. Verifier's note: The occupation prune is safe but saves about half at best for an insulator at half filling with many bands (a third only at 4 bands), and almost nothing for a metal at T=delta. So 24 bands at nk=64 still needs about 5.5 GB after it. The byte estimate with a refusal that names the number is the repair; the prune before the allocation is an addition. The counts of _prune itself on a folded supercell are smaller only because the velocity does not couple the folded sectors, so they do not hold for a general cell.

Related record: none (qtci_shg.md records the memory of the pairs and Taylor clusters of the source kernel at large nk, not the weights array at many bands)

## 52. bug, minor: `wannier.py` (read_multicell_hamiltonian(skip_win=False) always raises, even when the sizes match)

Status (`wannier-4`): confirmed by the verifier; the finder marked it reproduced. Area `wannier`, line 306, `read_multicell_hamiltonian`.

The raise ValueError that should fire only when the geometry read from wannier.win has a different number of sites than the hr file sits outside the inner if, so every call with skip_win=False raises. The unconditional raise predates 33c6d5e0, which only replaced a bare raise at the same indentation, so it is not a regression. The default skip_win=True path works.

Case: Copies of examples/2d/wannier/hamiltonian.wannier and wannier.win; wannier.read_multicell_hamiltonian(input_file='hamiltonian.wannier', win_file='wannier.win', skip_win=False).

Measured: ValueError: the geometry read from wannier.win has a different number of sites than the Hamiltonian read from the hr file.

Oracle: The hr file has 1 orbital and wannier.read_geometry('wannier.win') gives 1 site, so the sizes match and no error is expected.

Verifier: The raise at line 306 of wannier.py is at the indentation of 'if not skip_win', outside the inner size check, so every call with skip_win=False raises. No caller in src, examples or tests passes skip_win=False (examples/2d/wannier/main.py uses the default and is a 'run' row of examples_status.tsv), which is why nothing shows it. Minor is the right level. Copies of examples/2d/wannier/hamiltonian.wannier and wannier.win: the hr file has 1 orbital and wannier.read_geometry gives 1 site; read_multicell_hamiltonian(input_file='hamiltonian.wannier', win_file='wannier.win', skip_win=False) raises ValueError, the geometry read from wannier.win has a different number of sites than the Hamiltonian read from the hr file. The default skip_win=True reads the same file.

Repair proposed: Indent the raise into the if len(h.geometry.r)!=len(h.intra) branch and drop the two prints, which also refer to the dummy kagome geometry g instead of the geometry read.

## 53. bug, minor: `kpmtk/densitymatrix_kpm.py` (get_total_energy_kpm is off by about sigma/sqrt(2 pi) per state at the Fermi level, unlike the density matrix it goes with)

Status (`kpm-dos-ldos-7`): confirmed by the verifier; the finder marked it reproduced. Area `kpm-dos-ldos`, line 936, `get_total_energy_kpm`.

get_total_energy_kpm integrates E*rho_J(E), the Jackson-broadened DOS rebuilt on a grid of ne points, with a sharp cut at the Fermi level, and renormalizes by the integral over the grid. The KPM density matrix and the Fermi count use instead the closed-form Jackson-damped step (_occupation_coefficients). When a level lies within the kernel width of E_F, the cut splits its broadened peak, and the energy picks up a spurious -sigma/sqrt(2 pi) per state, sigma the Jackson width. The occupation the density matrix describes contributes (E_n - mu) f_J(E_n), which is zero there. get_band_energy_kpm, the energy of the sparse KPM route, is Tr(H rho_KPM) and has no such error. So the dense KPM route of VJinteraction (integration="kpm", which calls get_total_energy_kpm for its final energy) and the sparse route report different energies for the same state. In a gapped state the grid cut and the renormalization still give an error about 25 times larger than that of the band energy.

Case: g = geometry.chain().get_supercell(6); g = g.set_finite(); h = g.get_hamiltonian(has_spin=False) (open 6-site chain, levels ±0.44504, ±1.24698, ±1.80194). mu = densitymatrix_kpm.get_fermi4filling_kpm(h, 2.5/6, nk=8, npol=npol) puts the Fermi level on the level -0.44504, half filled. hs = h.copy(); hs.shift_fermi(-mu); get_total_energy_kpm(hs, fermi=0., nk=8, npol=npol) and get_band_energy_kpm(hs, nk=8, npol=npol), npol=200 and 800; also filling 0.5 (Fermi level in the gap) at npol=200.

Measured: Filling 2.5/6, npol=200: total_energy_kpm -2.166745, band_energy_kpm -2.158831, exact -2.158834 (error 7.9e-3, 0.37%). npol=800: -2.160827 against -2.158834 (2.0e-3), so the error falls as 1/npol, like sigma. Filling 0.5 (gap): -3.493854 against exact -3.493959 (1.1e-4), band energy -3.493955 (4e-6). The closed form below equals get_band_energy_kpm to 1e-15 in all three cases.

Oracle: Exact sum of (E_n - mu) over the levels below mu, from eigvalsh. The level at mu contributes zero whatever its occupation. Second code path: get_band_energy_kpm.

Verifier: get_total_energy_kpm cuts the Jackson-broadened DOS on a grid at the Fermi level, while get_band_energy_kpm takes Tr(H rho_KPM). The docstring calls the grid cut consistent with the np.interp inversion of get_fermi4filling_kpm, but that function now uses the closed-form count (_moment_count), so the sentence is stale and the two routes are no longer consistent. Both energies are called in scftk/spinspin.py, in different branches. The error goes as 1/npol, so it is inside the usual KPM floor, and minor is the right severity. bug_audit_5.md only checks this energy by Hellmann-Feynman. Open 6-site chain, spinless, levels +-0.44504, +-1.24698, +-1.80194, nk=8. Filling 2.5/6 (Fermi level on the level -0.44504): npol=200 gives total_energy_kpm -2.166745, band_energy_kpm -2.158831, exact sum of (E_n-mu) below mu -2.158834, so errors -7.9e-3 and +2.4e-6. npol=800 gives -2.160827, error -2.0e-3, a factor 3.97 smaller. The agent's estimate -sigma/sqrt(2 pi) with sigma = pi scale/(2 npol), scale 2.69, is -8.4e-3 and -2.1e-3. Filling 0.5 (Fermi level in the gap): npol=200 error +1.05e-4 against 4.2e-6 for the band energy, npol=800 6.7e-6 against 6.6e-8. Severity by the verifier: minor.

Repair proposed: Compute Tr(H f_J(H)) from the trace moments that _kpm_trace already returns, with no grid: since x T_n = (T_{n+1} + T_{|n-1|})/2, E = N scale sum_n g_n c_n (mu_{n+1} + mu_{|n-1|})/2, with g the Jackson factors and c = _occupation_coefficients(2*npol, 0, 0). This needs one more moment (npol+1 polynomials). Or call get_band_energy_kpm. Verifier's note: Correct the stale docstring sentence with the repair.

Related record: none; bug_audit_5.md "Chased and cleared" checks get_total_energy_kpm by Hellmann-Feynman on a gapped and metallic chain only

## 54. bug, minor: `ldos.py` (dos_site_kpm interpolates a 5*npol grid instead of evaluating the series at the energies asked for)

Status (`kpm-dos-ldos-8`): confirmed by the verifier; the finder marked it reproduced. Area `kpm-dos-ldos`, line 83, `dos_site_kpm`.

dos_site_kpm (ldos.dos_site(mode="KPM")) builds the Jackson profile on 5*npol points over ±0.99 scale and interpolates it linearly onto the energies. At a peak the grid spacing is about 0.21 delta, so the value at a level is low by up to 0.7% of the maximum. Energies with 0.99 scale < |E| < scale also get exactly zero. dos_kpm was changed to evaluate the series at exactly the energies asked for. This routine was not.

Case: g = geometry.honeycomb_lattice().get_supercell(3); g = g.set_finite(); h = g.get_hamiltonian(has_spin=False); h.add_onsite(lambda r: 0.1*np.sin(1.3*r[0]+0.7*r[1])) (18-site flake). ldos.dos_site(h, i=4, mode="KPM", energies=es, delta=delta, scale=scale), with es the levels inside [-1,1] plus 41 points, for (scale, delta) = (10, 0.01), (10, 0.05) and (5, 0.1).

Measured: (10, 0.01), npol=1850: largest error 0.0706 at E=0.1057, where the exact value is 19.48 (0.36% of the maximum). (10, 0.05), npol=370: 0.0268 at a peak of 3.90 (0.69%). (5, 0.1), npol=93: 0.0105 (0.53%). The same moments contracted at the energies agree with the exact profile to 5e-15.

Oracle: The exact Jackson profile of the same expansion: mu_n = sum_m |psi_m(i)|^2 T_n(E_m/scale) from eigh, contracted with kpmtk.ldosmap.kpm_ldos_basis(es, scale, 2*npol).

Verifier: dos_site_kpm builds the profile on 5*npol points over +-0.99 scale and interpolates it linearly with interp1d and fill_value=0. bug_audit_9.md #31 moved the profile out of the k-loop and kept the interpolation without a decision on it. dos_kpm evaluates the series at the energies asked for. Dimer (2-site open chain, levels -1 and +1), site 0, with its own Jackson kernel coded from the closed formula of g_n and 2*npol moments. scale=10, delta=0.05 (npol=370): at 13 nodes of the internal grid around E=1 the code agrees with its kernel to 5.9e-14, at the 12 midpoints it is off by 0.0356 on a peak of 4.78 (0.75%). At E=1 the code gives 4.78902 against 4.80374. scale=5, delta=0.1 (npol=93): nodes 1.9e-14, midpoints 0.0190 on 2.45 (0.78%). With a level moved to 4.96 and scale=5 the code returns exactly 0 at E=4.96 and 4.97. Severity by the verifier: minor.

Repair proposed: Return generate_profile(mus, energies/scale).real/scale (zero outside |E|<scale), with no grid and no interp1d. Finding kpm-dos-ldos-4 gets this for free. Verifier's note: The suggested fix is right. Outside 0.99 scale the series itself is still defined up to |E|<scale.

Related record: none; bug_audit_9.md #31 moved the profile out of the k-loop and kept the interpolation

## 55. bug, minor: `peierls.py` (add_inplane_bfield(b) puts a field of 2b flux quanta per unit area, while add_peierls(B) puts B)

Status (`geometry-builders-7`): confirmed by the verifier; the finder marked it reproduced. Area `geometry-builders`, line 107.

The in-plane phase is b*2*z*(dx sin(phi pi) - dy cos(phi pi))*2 pi, the line integral of a vector potential whose curl is 2b. The out-of-plane field of add_peierls(B) goes through add_bfield(b=2B) with the phase b*y*dx/2*2 pi, a field B. So the same number gives an in-plane field twice the out-of-plane one. The user guide gives b only as the strength of the field with no unit, so this is a convention between two routines that do the same thing, and a user who rotates a field from out of plane to in plane at the same value gets twice the field.

Case: g = geometry.chain(); g.z = g.z+0.5; g.xyz2r(); h = g.get_hamiltonian(has_spin=False); h.add_inplane_bfield(b=0.1,phi=0.5); position of the band minimum on a 2001-point k-path.

Measured: The band minimum moves by 0.1 in units of the reciprocal vector, a Peierls phase of 2 pi x 0.1 per bond, so the flux density is 0.1/0.5 = 0.2 = 2b.

Oracle: A field B in flux quanta per unit area, the unit of add_peierls, with A_x = B z gives a phase 2 pi B z per bond and a shift B z = 0.05.

Verifier: The in-plane phase is b*2*z*(dx sin - dy cos)*2pi, a vector potential A_x = 2bz whose curl is 2b. add_peierls(B) gives a flux B per unit plaquette. reference-hamiltonian.md calls b only the strength of the field, with no unit, so the two routines use a different unit for the same number. This is a convention mismatch, and which unit to keep is the maintainer's choice. chain with z=0.5, add_inplane_bfield(b=0.1,phi=0.5): the phase of the (1,0,0) hopping is -0.1 x 2pi, so |A_x| per unit z is 0.2 = 2b. On a square-lattice strip, add_peierls(0.1) gives a plaquette flux of 0.100 x 2pi, read from the product of the four hoppings around a unit plaquette, so the field is B.

Repair proposed: Either drop the factor 2 in the inplane phase so b is the field in flux quanta per unit area like add_peierls, or state the unit in the docstring and in reference-hamiltonian.md. The first changes the numbers of the in-plane examples and of tests/moire/test_tbg_inplane_bfield_bands.py, so it is the maintainer's choice.

## 56. bug, minor: `spinwaves.py` (Dead code with no caller, one of it broken)

Status (`leaves-9`): confirmed by the verifier; the finder marked it reproduced. Area `leaves`, line 85, `SpinModel.setup_exchange; interpolatetk/outlier.py; interpolatetk/constrainedinterpolation.py; nonhermitiantk/orthogonality.py`.

spinwaves.SpinModel.setup_exchange calls self.get_hamiltonian, which SpinModel does not have, so it always raises AttributeError, and nothing calls it. interpolatetk/outlier.py (discard_outliers), interpolatetk/constrainedinterpolation.py (positive_interpolator) and nonhermitiantk/orthogonality.py (orthogonality_distribution) are imported nowhere in src, tests, examples, benchmarks, jupyter-notebooks or documentation. unreferenced_modules.md covers top-level modules only, so these submodules were not in its sweep. energeticstk/alloytk.py is also unreferenced, but bug_audit_2.md item 35 already records that.

Case: sm = spinwaves.SpinModel(geometry.square_lattice()); sm.setup_exchange(); grep over the whole repository for discard_outliers, positive_interpolator, constrainedinterpolation, orthogonality_distribution, setup_exchange

Measured: AttributeError: 'SpinModel' object has no attribute 'get_hamiltonian'; no importer of the three submodules.

Oracle: repository-wide grep of .py, .ipynb and .md files outside future_development

Verifier: SpinModel has no get_hamiltonian method, so setup_exchange always raises AttributeError, and nothing calls it. interpolatetk/outlier.py, interpolatetk/constrainedinterpolation.py and nonhermitiantk/orthogonality.py are imported nowhere. Both package __init__ files are empty, and the only imports of interpolatetk and nonhermitiantk elsewhere are atomicinterpolation and nhmethods/extract. A grep over .py, .ipynb and .md outside future_development for discard_outliers, positive_interpolator, constrainedinterpolation, orthogonality_distribution and setup_exchange finds only the defining files. setup_exchange calls self.get_hamiltonian (spinwaves.py line 86), and SpinModel defines no such method.

Repair proposed: Delete setup_exchange and the three submodules, following the maintainer's rule of 15 November 2026 that code with no caller can be removed.

Related record: none for these four; alloytk in bug_audit_2.md item 35

## 57. bug, minor: `scftk/densitymatrix.py` (The normal-state mean-field loop never reaches the device-resident density matrix of Tier 2c)

Status (`backends-7`): confirmed by the verifier; the finder marked it reproduced. Area `backends`, line 391, `scftk.densitydensity._get_dm_ed`.

The file is src/pyqula/scftk/densitydensity.py, line 391. For a normal-state Hamiltonian with a dict interaction, _get_dm_ed takes densitymatrix.full_dm_accumulate_sparse, which diagonalizes through peigh_bloch and contracts on the host. Under pyqula.gpu.set_gpu(True) the solves go to the device and the (nk,n,n) eigenvectors come back to the host every iteration, which is the transfer Tier 2c says it removed from the SCF loop. Only full_dm_accumulate (h.get_density_matrix, the BdG route) calls fulldmjax.full_dm_gpu. The sparse route entered _get_dm_ed in 71dd6af7 (12 September 2026), six days before Tier 2c (3bfaa351, 18 September 2026), so Tier 2c was built on a function the normal-state loop had stopped using.

Case: h0 = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True); gpu.set_gpu(True); htk.eigenvectors.gpu_min_dimension = 1 (so the four-orbital cell takes the device route); h0.get_mean_field_hamiltonian(U=2.0, filling=0.5, mf="ferro", nk=4, tol=1e-6), with htk.eigenvectorsjax.peigh_bloch_gpu, densitymatrix.full_dm_accumulate_sparse and dmtk.fulldmjax.full_dm_gpu wrapped to count calls.

Measured: peigh_bloch_gpu 19 calls, full_dm_accumulate_sparse 1 call, full_dm_gpu 0 calls.

Oracle: documentation/gpu_porting_plan.md, Tier 2c

Verifier: Under gpu.set_gpu(True) the normal-state mean-field loop diagonalizes on the device but builds the density matrix on the host, and never calls fulldmjax.full_dm_gpu. Tier 2c of gpu_porting_plan.md describes the device route as the route of the SCF loop. The finder names the wrong function, though: the per-iteration call is not _get_dm_ed. Spinful honeycomb, gpu.set_gpu(True), htk.eigenvectors.gpu_min_dimension = 1, jax on the CPU. Positive control: h.get_density_matrix(ds=[(0,0,0)],nk=4) calls full_dm_gpu once, so the counter works. h.get_mean_field_hamiltonian(U=2.0,filling=0.5,mf='ferro',nk=4,tol=1e-6), which converges, makes 19 calls of peigh_bloch_gpu, 18 of densitymatrix.full_dm_accumulate_sparse_with_fermi, 1 of full_dm_accumulate_sparse and 0 of full_dm_gpu.

Repair proposed: In _get_dm_ed, when bloch_on_gpu(h.get_hk_gen()) is not None, take full_dm_accumulate(h, ds=ds, nk=nk, delta=T) (or a device kernel restricted to the pairs) instead of the host route; otherwise state in the plan that the normal-state loop does not use Tier 2c. Not timed: the gain is a host-device transfer, which only a card can measure. Verifier's note: The loop runs through dm_and_fermi in scftk/densitydensity.py (densitydensity, about line 1043), which calls full_dm_accumulate_sparse_with_fermi on every iteration. _get_dm_ed and full_dm_accumulate_sparse are reached only once. A device route has to go into full_dm_accumulate_sparse_with_fermi (Fermi search and density matrix from the same device eigenvalues), not into _get_dm_ed.

Related record: none; documentation/gpu_porting_plan.md Tier 2c describes the device route as the SCF loop's

## 58. bug, minor: `integration.py` (peak_integrate adds the wrong intervals and concatenates quad tuples)

Status (`backends-8`): confirmed by the verifier; the finder marked it candidate. Area `backends`, line 153, `peak_integrate`.

peak_integrate returns i1+i2+i2: it drops the first interval and counts the third twice, and since scipy's quad returns (value, error) tuples, the sum concatenates them into a tuple of six numbers instead of a number. It has no caller in src, tests or examples, so by the maintainer's rule on dead code it can simply be removed.

Case: integration.peak_integrate(f, x0, x1, xp, dp) for any f

Measured: By reading: the return value is a 6-tuple (i1[0], i1[1], i2[0], i2[1], i2[0], i2[1]).

Oracle: quad over the three intervals summed: i0[0]+i1[0]+i2[0]

Verifier: peak_integrate returns i1+i2+i2. It drops the first interval, counts the third twice, and concatenates the (value, error) tuples of quad. It has no caller in src, tests, examples, notebooks or documentation outside future_development, so it can be deleted under the maintainer's rule on dead code. The agent confirmed it by reading and did not run it. integration.py line 153 is 'return i1+i2+i2' with i0, i1, i2 = quad(...) tuples, so the result is a 6-tuple. A repository-wide grep finds peak_integrate only in its own definition.

Repair proposed: Remove the function.

## 59. optimization, high: `topology.py` (The Wannier-center flow diagonalizes every (t,k) point serially and keeps all occupied states in memory)

Status (`topology-6`): confirmed by the verifier; the finder marked it candidate. Area `topology`, line 728, `wannier_centers`.

wannier_centers is the default route of h.get_topological_invariant() for a 2D or 3D Hamiltonian with time reversal (z2_invariant, z2_wannier_winding, z2_invariant_3d with six planes) and of chern(integration="wannier") and chern_vector. It calls occupied_states once per point of the nt x nk grid in a Python loop (a Bloch build and an algebra.eigh each), keeps the occupied states of the whole grid in a list, and then parallel-transports the n-dimensional states with an SVD and a numba rotation per k. It also smooths the first state across t, which does not change any Wilson-loop eigenvalue. The eigenvalues only need, for each t, the product of the unitary parts of the nocc x nocc link matrices. z2_wannier_winding also runs _min_direct_gap, 625 serial eigvalsh and four Nelder-Mead searches, which could use the same batch.

Case: Kane-Mele 0.1 plus Rashba 0.05 on geometry.honeycomb_lattice(), has_spin=True, h.get_supercell(4) (64 orbitals, sparse); topology.wannier_centers(h,nk=100,nt=100,full=False,write=False), the defaults of z2_wannier_winding.

Measured: Call path: h.get_topological_invariant() -> z2_invariant(nk=60,nt=60) -> z2_wannier_winding -> wannier_winding -> wannier_centers: 3600 serial Bloch builds and eigh, 3600 SVD and rotations of n-dimensional states. z2_wannier_winding defaults to 100x100 (1e4), z2_invariant_3d does six planes, chern_vector three planes of 30x100. Memory O(nt*nk*nocc*n), 330 MB at 64 orbitals and 100x100. After: the same number of eigh, batched and numba-parallel through peigh_bloch per block of rows of t, memory O(rows*nk*n^2), and nt*nk products of nocc x nocc matrices. Centers agree to 5.4e-15 at the small size.

Verifier: wannier_centers builds occupied_states for every point of the nt x nk grid in a Python list comprehension, keeps them all, and transports them with smooth_gauge per k. It is the route of z2_invariant, z2_wannier_winding, wannier_winding and chern(integration='wannier'). The prototype is equivalent by construction: the unitary parts of the links along the path from k=0 to k=1, closed by the overlap of the states at k=1 with those at k=0, which is what uij(wf0, wfs[-1]) does after the transport. The smoothing of the first state across t does not enter any eigenvalue. Script at the small size (Kane-Mele 0.1 plus Rashba 0.05 on a 2x2 honeycomb supercell, 16 orbitals, sparse, nk=12, nt=8): largest circle distance between the sorted centers of the two routes 5.4e-15. Runs with AUDIT_SMALL=1 through the wrapper, exit 0, both routes warmed before the clock.

Repair proposed: Build the k-points of a block of rows of t, diagonalize them with htk.eigenvectors.peigh_bloch (hk_matrix_batch inside, so a sparse supercell works), keep the lowest nocc columns (or those below zero), and for each t multiply the unitary parts of V_i^dag V_(i+1), closing with the raw overlap V_(nk-1)^dag V_0. The centers are minus the phases of its eigenvalues, as now. The atomic gauge is a diagonal phase per orbital on the columns, and the image at k=1 the phase exp(-2 pi i x_loop). Drop the smoothing of the first state across t, and let _min_direct_gap batch its mesh too. Verifier's note: The prototype covers gauge='lattice', nocc=None, loop=0, pump=1 in 2D only. The repair needs nocc given, loop and pump, kfix in 3D and the atomic gauge with its closing phase, as the finding says, and the refusal when the occupied count changes.

Timing script: `topology_1.py` (checked by the verifier: true).

## 60. optimization, high: `embeddingtk/embedded.py` (The embedded density matrix computes the lower half of its contour, the Hermitian conjugate of the upper one)

Status (`green-embedding-transport-5`): confirmed by the verifier; the finder marked it candidate. Area `green-embedding-transport`, line 197, `get_dm`.

get_dm integrates G(z + i delta) on the upper semicircle and G(z - i delta) on the lower one, and adds four end Green's functions. For a Hermitian H and a Hermitian defect m, G(z*) = G(z)^dagger, and the points of the lower contour are the conjugates of the upper ones, so the lower integral is the Hermitian conjugate of the upper one, and the two lower ends are the conjugates of the two upper ones. object2selfenergy and boundary_embedding_gf define the advanced selfenergy as this conjugate, so it also holds with a selfenergy. Half of the Green's functions of every embedded density matrix in 1D and 2D, and of Embedded_Hamiltonian, are computed twice. Every iteration of an embedded mean field pays it. With a non-Hermitian m the two halves differ and both are needed.

Case: Checks: Embedding(h, m=hm), h = geometry.chain().get_hamiltonian(has_spin=False), hm with onsite 0.7; the spinful chain with add_swave(0.2) and an exchange [0,0,0.6] defect; geometry.square_lattice() with an onsite 0.5 defect through embedding.contour_source at eps=1e-3; embed_hamiltonian of a 4-site 0D chain with a selfenergy matrix that has a complex Hermitian part. Timing: 2x2 supercell of the spinful honeycomb lattice, onsite 0.1, exchange [0,0,0.8] on one site, default 2D mode, eb.get_density_matrix().

Measured: Call path: Embedding.get_density_matrix -> embedded.get_dm -> complex128contour twice plus four end Green's functions -> get_gf at each point (one decimation in 1D, up to nk_contour_cap=50 chain decimations in 2D through ContourGreen). max|Rr - Ra^dagger| is 0, 1.1e-16, 0 and 4.4e-16 on the four checks, with 29+29, 57+57, 41+41 and 53+53 Green's functions per contour, the two halves always taking the same number of points. The prototype agrees with get_dm to 1.1e-16 on the timing system. Cost 2 N C + 4 C now and N C + 2 C after, N the points of one half and C one Green's function, so a factor 2 at any size.

Verifier: For a Hermitian H and m the lower contour is the Hermitian conjugate of the upper one point by point, and object2selfenergy defines the advanced selfenergy as the conjugate. The k-mesh of ContourGreen depends only on |Im z + delta|, the same for the two halves. get_dm computes both halves and four ends. The reuse of keep_green_mesh covers the 3D tetrahedra only. The agent's own cases, all complex Hermitian. Spinful chain with Rashba 0.3, exchange [0.1,0.2,0.3], onsite 0.2 and a defect with an extra exchange [0.3,0,0.6]: 29 and 29 points, max|Rr - Ra^dagger| 5.9e-16, ends 4.8e-15, proposed against get_density_matrix 1.1e-16. The same with s-wave 0.2: 81 and 81 points, 1.5e-16, proposed against get_dm 2.1e-16. A chain with m a 2-cell supercell and a complex bond defect: 37 and 37 points, 4.4e-16, 6.8e-17. A 2D case through ContourGreen (spinful honeycomb, sublattice imbalance 0.6, Rashba 0.2, exchange, a magnetic defect, eps=1e-2): 21 and 21 points, the lower points exactly the conjugates of the upper ones, max|Rr - Ra^dagger| 4.4e-16, ends 2.2e-16. The timing script at the small size gives maxdiff 0.

Repair proposed: When H and m are Hermitian (any selfenergy, since its lower half is defined as the conjugate), compute only Ra and F = G(i delta/2) - G(emin + i delta/2), and take rho = i(Ra - Ra^dagger)/(2 pi) + delta/(2 pi) (F + F^dagger). Keep the two halves for a non-Hermitian system. Verifier's note: Test the Hermiticity of m before taking the shortcut. The full size of the timing script calls the 2D density matrix four times with its warm-up calls, and the cost of that call scatters strongly, so give the job enough time.

Related record: The 3D tetrahedra already reuse the upper half through simplexdos.keep_green_mesh (qtci_dos_green.md, bug_audit_7.md, 0922319b). The 1D and 2D embeddings and Embedded_Hamiltonian are not covered.

Timing script: `green-embedding-transport_1.py` (checked by the verifier: true).

## 61. optimization, high: `neighbor.py` (get_hamiltonian(tij=function) calls the Python function on every pair of every cell, N^2 per cell, before cutting at rcut)

Status (`geometry-builders-8`): confirmed by the verifier; the finder marked it candidate. Area `geometry-builders`, line 166.

Call path: g.get_hamiltonian(tij=f) on a periodic 1D, 2D or 3D geometry goes to the multicell branch of htk/g2h.py, then multicell.parametric_hopping_hamiltonian, which calls neighbor.parametric_hopping for the cell 0 and for every forward cell within rcut; parametric_hopping loops over all N^2 pairs in Python and calls f on each. Afterwards g2h.cut_pairs zeroes every pair farther than rcut (5.0 by default). So for a periodic geometry, or whenever rcut= is given, the values beyond rcut are computed and thrown away. This path is behind every model built from a function, and behind distance_cut_interaction (the Vr of the mean field, the RPA and the BSE). Cost now: (number of forward cells + 1) x N^2 Python calls, about 5 N^2 in 2D. After: a KD-tree query per cell and one call per pair within rcut, about 5 x N x (pairs per site within rcut), linear in N. The prefilter is exact only where a cut exists; a finite flake with rcut=None and a box of cells (nc=, cutoff=) keep every pair, so they must keep the current loop. parametric_hopping_spinful has the same loop. The reciprocity check that follows costs one call per stored bond in both versions.

Case: g = geometry.honeycomb_lattice().get_supercell(30) (1800 sites); f(r1,r2) = exp(-3(|r1-r2|-1)), 0 at zero distance; h = g.get_hamiltonian(tij=f,has_spin=False,is_sparse=False).

Measured: Call path above; hit once per Hamiltonian build from a function, and once per interaction build. Scaling now O(N^2) Python calls per cell, after O(N) calls per cell. The timing script compares the full hopping dictionaries; with AUDIT_SMALL (18 sites) maxdiff = 0.

Oracle: The hopping dictionary of the current build.

Verifier: The call path is real: g2h, then multicell.parametric_hopping_hamiltonian, then neighbor.parametric_hopping, which makes N^2 Python calls per cell before cut_pairs zeroes everything beyond the cut (5.0 by default in a periodic system, cut_pairs keeps dist <= rcut+1e-6). The KD-tree prototype with RCUT+1e-6 plus the diagonal of cell 0 gives the same matrices. The agent added a warm-up call to the script. AUDIT_SMALL=1 through the wrapper, honeycomb 3x3 supercell (18 sites, 9 cells): maxdiff = 0.000e+00. Before its warm-up the small 'current' was 1.369 s, almost all first-call cost; after it 0.014 s. No timing taken here.

Repair proposed: Give parametric_hopping (and parametric_hopping_spinful) an optional rmax; when given, find the pairs within rmax+1e-6 with cKDTree(r1).sparse_distance_matrix(cKDTree(r2),...) plus the diagonal of the cell 0, and call fc only on them. Pass rmax=cut from g2h when cut is not None, and keep the full loop when cut is None. Verifier's note: Keep the full loop when cut is None (a finite flake or a box of cells), as the finder says. The 1e-6 tolerance of the KD-tree query must match _TOL of g2h.

Timing script: `geometry-builders_1.py` (checked by the verifier: true).

## 62. optimization, high: `rotate_spin.py` (global_spin_rotation turns a sparse Hamiltonian dense with a dense 2N x 2N rotation)

Status (`geometry-builders-9`): confirmed by the verifier; the finder marked it candidate. Area `geometry-builders`, line 70.

Call path: h.global_spin_rotation(vector,angle), and every routine that rotates the spin of a whole Hamiltonian, goes to rotate_spin.hamiltonian_spin_rotation, which calls global_spin_rotation for h.intra and every hopping. build_rotation_matrix returns np.kron(np.eye(n),rot), a dense 2N x 2N array, and R @ m @ R^dagger is then a dense product. The result is dense while h.is_sparse stays True, so the storage flag and the matrices disagree. For a sparse Hamiltonian (more than limits.densedimension orbitals) the rotation needs 16 (2N)^2 bytes per matrix, 6.4 GB at N=10^4 sites, and O(N^3) time per matrix. After: scipy.sparse.kron keeps R sparse with 4N entries, each product costs O(nnz) and the result stays sparse. The same R is reused for every matrix.

Case: g = geometry.honeycomb_lattice().get_supercell(30) (1800 sites, 3600 orbitals); h = g.get_hamiltonian(is_sparse=True); h.add_exchange([0,0,0.3]); h.add_rashba(0.1); h.turn_multicell(); h.global_spin_rotation(vector=[1,0,0],angle=0.25).

Measured: Checked: after the rotation sp.issparse(h.intra) is False and every hopping is dense, with h.is_sparse True. Scaling now O(N^2) memory and O(N^3) time per matrix, after O(nnz). With AUDIT_SMALL (64 orbitals) the prototype matches the current matrices with maxdiff = 0.

Oracle: The matrices of the current rotation.

Verifier: build_rotation_matrix returns np.kron(np.eye(n),rot), so R @ m @ R^dagger turns a sparse matrix dense while h.is_sparse stays True. The prototype with scipy.sparse.kron gives the same matrices. The agent also added a warm-up call to this script. AUDIT_SMALL=1, honeycomb 4x4 supercell, spinful with exchange and Rashba (64 orbitals, 9 matrices). After h.global_spin_rotation the script reports 'result sparse: False', and maxdiff = 0.000e+00 against the sparse prototype. No timing taken here.

Repair proposed: In build_rotation_matrix return scipy.sparse.kron(identity(n),rot,format="csr"), and in global_spin_rotation keep the input format (sparse in, sparse out; a dense input can still use the dense product). Verifier's note: The n=1 failure of scipy.sparse.bmat recorded in the comment does not concern sparse.kron, but check a one-site cell once.

Timing script: `geometry-builders_2.py` (checked by the verifier: true).

## 63. optimization, high: `qpitk/tmatrix.py` (T-matrix QPI rebuilds and rediagonalizes the Bloch mesh for every energy)

Status (`leaves-1`): confirmed by the verifier; the finder marked it candidate. Area `leaves`, line 147, `get_qpi_tmatrix, tmatrix_qpi_lattice, bloch_green_mesh`.

get_qpi_tmatrix calls tmatrix_qpi_lattice once per energy, and each call runs bloch_green_mesh, which evaluates H(k) on the nk x nk mesh in a Python comprehension and calls np.linalg.eigh on all of it. The Hamiltonian does not depend on the energy, so the mesh can be diagonalized once and only G0(k,w) = U diag(1/(w+i delta-E)) U^dag formed per energy.

Case: get_qpi(mode="tmatrix") with its defaults (80 energies, nk=20); timing script: spinful honeycomb with add_rashba(0.2), add_exchange([0,0,0.3]), add_onsite(0.1), impurity=1.5, delta=0.1, nk=30, 60 energies, qs = tmatrix_qmesh(30,2)

Measured: Call path get_qpi -> _qpi_tmatrix -> get_qpi_tmatrix -> tmatrix_qpi_lattice -> bloch_green_mesh, once per energy. With the defaults, 80 x 400 = 32000 Python Bloch evaluations and 80 batched eigh of 400 matrices, against 400 and 1. Cost now O(Ne nk^2 (t_hk + n^3)), after O(nk^2 (t_hk + n^3) + Ne nk^2 n^3), the last term the per-energy einsum. Prototype agrees to 1.3e-14 at the small size.

Oracle: maxdiff of the prototype against get_qpi_tmatrix

Verifier: get_qpi_tmatrix calls tmatrix_qpi_lattice once per energy, and each call runs bloch_green_mesh, which rebuilds H(k) in a Python comprehension and rediagonalizes the whole mesh. The prototype diagonalizes once and forms G0 per energy. AUDIT_SMALL=1 through the wrapper, spinful honeycomb with Rashba, exchange and onsite, nk=6, 3 energies: maxdiff = 1.332e-14. The script warms both paths before timing. No timing taken here.

Repair proposed: In get_qpi_tmatrix build the mesh once with htk.eigenvectors.hk_matrix_batch, diagonalize it once, and pass (es, us) to tmatrix_qpi_lattice instead of calling bloch_green_mesh inside the energy loop.

Timing script: `leaves_1.py` (checked by the verifier: true).

## 64. optimization, medium: `multicell.py` (Bloch Hamiltonians of a sparse Hamiltonian are built one k-point at a time as sparse sums, behind every k-mesh routine on a supercell)

Built on 23 December 2026, `bug_audit_14.md` (extras-1, the whole mesh from one product).

Status (`core-hamiltonian-6`): confirmed by the verifier; the finder marked it candidate. Area `core-hamiltonian`, line 132, `hk_gen (sparse branch), used through htk.eigenvectors.hk_matrix_batch`.

h.get_supercell(n) returns a sparse Hamiltonian whatever its size. Its generator, the sparse branch of multicell.hk_gen, carries no bloch_data, so hk_matrix_batch (behind peigh_bloch and peigvalsh_bloch) cannot use bloch_sum_batch and calls the closure per k-point: one sparse multiply and one sparse add per hopping, a geometry.bloch_phase call per hopping, then todense. Call path: get_bands (bandstructure.get_bands_nd), the density matrix (densitymatrix.full_dm_accumulate, behind get_vev, get_magnetization, get_density_matrix), vev.kresolved_orbital_vev, spectrum.eigenvalues_kmesh and the DOS, on any supercell. It runs once per k-point, nk^2 times per call (900 on a 30x30 mesh). For a small supercell this per-k Python and scipy overhead is larger than the eigvalsh of the small matrix it feeds. Now O(nk * nhop * (nnz + sparse-call overhead) + nk*n^2) with a Python loop over k; proposed O(nhop * nk * nnz + nk*n^2) in numpy, with no Python loop over k. The mean-field loops densify first and are not on this path.

Case: h = geometry.honeycomb_lattice().get_hamiltonian(); hs = h.get_supercell(4) (sparse, 64 orbitals); a 30x30 k-mesh; hk_matrix_batch(hs.get_hk_gen(), ks) against a scatter of the COO entries of every hopping times exp(2 pi i k.d) into the dense stack

Measured: call path hk_matrix_batch -> bloch_sum_batch (None, no bloch_data) -> per-k closure with 9 sparse sums and a todense, nk^2 times per call. The prototype gives the same stack exactly (maxdiff 0 at the small size). No timing taken here.

Oracle: the current sparse generator as reference: the prototype reproduces its stack to machine precision

Verifier: h.get_supercell returns a sparse Hamiltonian at any size, for a repetition and for a matrix. The sparse branch of multicell.hk_gen returns a closure with no bloch_data, so hk_matrix_batch cannot use bloch_sum_batch and calls the closure once per k-point, with one sparse product and one sparse sum per hopping and a todense. The agent counted the calls on a small supercell. The prototype gives the same stack. Not recorded. Honeycomb, spinful, get_supercell(2): is_sparse True, dimension 16; the matrix supercell [[2,0,0],[0,2,0],[0,0,1]] is sparse too. Calls of the per-k sparse closure, counted by wrapping multicell.hk_gen: get_bands(nk=20) 20 calls, get_density_matrix(nk=6) 37 calls, get_dos(nk=6, mode='ED') 36 calls, so one call per k-point and no dense copy first. Timing script at the small size (dimension 16, 25 k-points): maxdiff 0 between hk_matrix_batch and the scatter of the COO entries. The script has a warm-up and runs with AUDIT_SMALL=1 through the wrapper. Severity by the verifier: opt-medium.

Repair proposed: Give the sparse generator the hopping data (the sparse matrices and their cells) and let bloch_sum_batch scatter each hopping's COO entries times its phases over all k at once into the dense stack, as the prototype does. A second option is for get_supercell to follow the default of get_hamiltonian (sparse only above limits.densedimension), so that a small supercell gets the dense generator, which already has bloch_data. Verifier's note: The first option, bloch data on the sparse generator, changes no interface. The second, a dense supercell below limits.densedimension, changes what get_supercell returns and every caller that tests is_sparse, so it is a larger decision. The sparse generator drops hoppings with sum|m| below 1e-7 and the prototype keeps them, which changes nothing at that level.

Related record: none (bug_audit_2.md item 31 is about current_bands bypassing hk_matrix_batch, not this cost)

Timing script: `core-hamiltonian_3.py` (checked by the verifier: true).

## 65. optimization, medium: `conductivitytk/kpmkubo.py` (The Kubo-Bastin dc tensor rebuilds the Chebyshev contraction at every Fermi level)

Built on 23 December 2026, `bug_audit_14.md` (speed-interacting-8).

Status (`linear-optics-1`): confirmed by the verifier; the finder marked it candidate. Area `linear-optics`, line 1052, `bastin (and absorptive, line 970)`.

bastin() takes the symmetric part of the dc tensor from absorptive(st,mu,[0.],fermi=mf), called inside a loop over the Fermi levels. Each call rebuilds Y = mu @ phi on all ne = 4M energy nodes, with M = 2 npol. This costs 2 nd^2 M^2 ne = 8 nd^2 M^3 multiply-adds, with nd the number of Cartesian directions that carry a current. Y does not depend on the Fermi level. Only the weights q_j and the contraction over the few nodes near the Fermi edges do. So a scan over nF Fermi levels does nF builds of Y per random vector. The docstring of dc_conductivity says that an array of Fermi levels costs almost nothing more, and kpm_optical_conductivity.md says that a scan costs one more energy integral per level. Neither statement accounts for the rebuild. Take M = 344 (delta = 0.05 on a honeycomb cell, Jackson kernel) and nd = 2. One build is then about 1.3e9 multiply-adds. With 100 Fermi levels and the default ntries = 10 this adds up to 1.3e12 per call. That is ten times the moments of a 1e4-orbital cell (about 1.4e11), and of the same order at 1e5 orbitals. The wasted cost does not depend on the number of orbitals.

Case: g = geometry.honeycomb_lattice().get_supercell(40), h = g.get_hamiltonian(has_spin=False) (3200 orbitals), h.add_haldane(0.1), random onsite of width 0.3 (seeded). Call: kpmkubo.dc_conductivity(h, fermi=np.linspace(-1.5,1.5,81), delta=0.1, npol=160, ntries=2, seed=7), the default mode='bastin' and the stochastic trace.

Measured: Call path: h.get_dc_conductivity -> kpmkubo.dc_conductivity -> _dc_bastin -> bastin, once per random vector -> absorptive(st,mu,[0.],fermi=mf), once per Fermi level -> Y = mu.real@phit + 1j*(mu.imag@phit) on every node. The cost is now ntries*nF*8 nd^2 M^3. After the fix it is ntries*8 nd^2 M^3, plus ntries*nF*nj*M*nd^2 for the weights and the contraction over the nj nodes near the edges. The saving is (nF - 1)*8 nd^2 M^3 per vector, independent of N. The prototype in the timing script gives the same tensor at the small size, maxdiff 0.

Verifier: The agent read bastin() and absorptive(): bastin calls absorptive(st,mu,[0.],fermi=mf) inside the loop over the Fermi levels, and each call rebuilds Y = mu @ phi on all the nodes. Y does not depend on the Fermi level, only the weights of _box_weights do. The docstring of dc_conductivity says that an array of Fermi levels costs almost nothing more, and kpm_optical_conductivity.md says one more energy integral per level, so the rebuild is not recorded. A route that builds Y once per set of moments gives the same tensor bit for bit. The timing script compares the whole call both ways with the same setup and seed, and it runs with AUDIT_SMALL=1 through the wrapper (exit 0, 32 orbitals, maxdiff 0); The agent did not edit it. Spinless honeycomb 3x3 supercell (18 orbitals), add_haldane(0.1), seeded random onsite of width 0.4. kpmkubo.dc_conductivity(h, fermi=np.linspace(-1.2,1.2,7), delta=0.15, npol=30, ntries=3, seed=11), M=60. With counters on the module functions: 3 calls of bastin, 21 calls of absorptive and 21 builds of phi, meaning ntries*nF builds of Y. The agent's own route (Y once per vector, then _box_weights and _contract per level, plus _bastin_integral) against the call: maxdiff 0 on a tensor of maximum 0.586 (sigma_xx 0.586 and 0.309 at the two end levels, sigma_xy -0.478 at the middle one).

Repair proposed: Build Y once per set of moments. For example, split absorptive into one helper that returns Y (with the nodes E and the inside mask) and a second one that takes Y, a list of Fermi levels and the frequencies. bastin then calls the second helper once with every Fermi level. The weights from _box_weights and the call to _contract stay per level.

Related record: none. kpm_optical_conductivity.md line 61 gives the expected cost of a scan (one more energy integral per Fermi level), but it does not mention that Y is rebuilt.

Timing script: `linear-optics_1.py` (checked by the verifier: true).

## 66. optimization, medium: `conductivitytk/nonlineardc.py` (dc tensors build full n x n products where only the multiplet blocks are read)

Status (`nonlinear-optics-1`): confirmed by the verifier; the finder marked it candidate. Area `nonlinear-optics`, line 285, `_band_blocks, _batch_tensors, _batch_tensors3, _mesh_tensors`.

_band_blocks builds Y(p) = (h1 inv^p) @ h1 as full batched (n,n) products. That is 9 products per power p, including the zero z rows of a planar cell: 27 for term="all" (p = 1, 2, 3) and 9 for drude or bcd. Every block is then masked with np.where(same, ...) to the entries inside one degenerate multiplet, which is just the diagonal for a nondegenerate spectrum. _mesh_tensors asks shg._eigenbasis_derivatives for the full rotation wc @ h2 @ wb, two products per second-order vertex, but h2 is read only on those same entries. _batch_tensors3, the third-order BCP term, does the same with UU = U @ U. Per k-point in 2D, term="all" costs 37 (n,n) products: 4 for h1, 6 for h2 and 27 for Y. Only 7 are needed: 4 for h1 and one per h2 vertex, plus O(n^2) gathers. The diagonalization and the h1 rotation stay O(n^3) per k-point.

Case: geometry.honeycomb_lattice().get_hamiltonian(has_spin=False), add_sublattice_imbalance(0.5), add_haldane(0.05), strain.uniaxial_strain(h,d=[1,0.4,0],s=0.15), shift_fermi(-0.9), then get_supercell(3) (18 bands) at nk=40 and get_supercell(6) (72 bands) at nk=16, T=0.05. The call is nonlineardc._mesh_tensors(h,nk,T,1e-6), the path of nonlinear_dc_conductivity(term="all") and of berry_curvature_dipole.

Measured: The call path is nonlinear_dc_conductivity or berry_curvature_dipole, then _channel_tensors, then _mesh_tensors. Each k-batch runs shg._eigenbasis_derivatives and _batch_tensors, which calls _band_blocks. This happens once per k-point: 10^4 k-points at the default nk=100 in 2D, and twice for a spin channel. Per k-point, term="all" now costs eigh + 37 (n,n) products and would cost eigh + 7. drude now costs eigh + 19 and would cost eigh + 7. bcd now costs eigh + 13 and would cost eigh + 4. In every case the Y blocks drop from O(n^3) to O(n^2). The prototype reproduces the package tensors to 2.5e-16 relative on an 8-band supercell. It also does so to 8e-16 on a spinful Rashba 2x2 supercell and on a spin-degenerate supercell, where every multiplet is a pair. No timing was taken on this machine.

Oracle: The package's own _mesh_tensors on the same Hamiltonian and mesh, for all four tensors uu, uGt, uG2 and uOmega.

Verifier: The agent read _band_blocks, _batch_tensors, _batch_tensors3 and _mesh_tensors. Y(p) is built as nine full batched (n,n) products per power, the z rows included, and every block is then masked with the multiplet mask; the traces read U and X only inside a multiplet. The path is the one of nonlinear_dc_conductivity and berry_curvature_dipole, once per k-point. The prototype that contracts only the multiplet entries gives the four tensors of the package, also where every multiplet is a pair. The third-order kernel is not in the prototype, so the agent checked it with its own sum over multiplets. Not recorded: nonlinear_response.md ('Only what the term reads' and its review) cut which vertices and which Y(p) are built, not the full products. The timing script runs with AUDIT_SMALL=1 through the wrapper (exit 0, 8 bands, relative maxdiff 2.5e-16) and the agent did not edit it. Strained Haldane honeycomb metal (sublattice imbalance 0.5, add_haldane(0.05), uniaxial_strain(d=[1,0.4,0], s=0.15), shift_fermi(-0.9)), 2x2 supercell, nk=6, T=0.05, prototype against nonlineardc._mesh_tensors. Spinless (8 bands, no degenerate pair): maxdiff 7.6e-17 on tensors of maximum 0.059 (uu), 0.017 (uGt), 0.302 (uG2), 0.0090 (uOmega). Spin-degenerate spinful (16 bands, 576 off-diagonal multiplet entries): 3.3e-16 on 0.117, 0.034, 0.603, 0.018. Spinful with Rashba 0.2 and exchange (0.1,0.2,0.3): 2.8e-16 on 0.040, 0.058, 0.333, 0.044. Third order, _batch_tensors3 on 16 k-points against explicit sums restricted to each multiplet: spin-degenerate cell M 1.4e-14 on 179.1 and N 3.6e-15 on 97.8; Rashba cell M 3.6e-14 on 72.7 and N 1.1e-13 on 579.1.

Repair proposed: In _band_blocks, take the entries (k,n,m) = np.nonzero(same). Gather the rows h1[k,:,n,:]*inv[k,n,:]**p and the columns h1[k,:,:,m], and contract them to (E,3,3) blocks. The cost is O(E n), with E about nk*n entries. Write the traces of _batch_tensors as einsum("e,ea,ebc->abc", w[k,n], h1[k,:,m,n], X). Give shg._eigenbasis_derivatives an option to return a vertex only on given entries: one product M @ wb, then a gather with conj(wb). Use it here for h2. _batch_tensors3 takes the same entries, with (U U)_nm summed inside the multiplet only. Verifier's note: The timing script and its prototype cover the second-order tensors only. The third-order kernel reads the same entries (my multiplet sum reproduces M and N), but it has no prototype with a timing.

Related record: none (nonlinear_response.md, 'Only what the term reads', and bug_audit_7 cut the vertices and the powers Y(p) that are built, not the full products themselves)

Timing script: `nonlinear-optics_1.py` (checked by the verifier: true).

## 67. optimization, medium: `bsetk/spinflip.py` (magnon_energies computes every eigenvector and the back-solve only to pick the excitation branch)

Status (`bse-3`): confirmed by the verifier; the finder marked it candidate. Area `bse`, line 823, `_excitation_energies`.

_excitation_energies, behind magnon_energies, get_magnon_energies and every q-point of magnon_bands_tdhf(by="energy"), calls solve_pseudo_hermitian(M, n1) with vectors. That is eigh with vectors of the whole (n1+n2) Casida problem and a triangular solve with n1+n2 right-hand sides, followed by a normalization, only to keep the n1 modes of largest norm X^dag X - Y^dag Y. When the Cholesky of K = S M succeeds, x^dag K x = E x^dag S x with K positive definite, so the sign of every energy is the sign of its norm and the branch is exactly the n1 positive eigenvalues, which solve_pseudo_hermitian(M, n1=n1, positive=True, vectors=False) gives from eigh(eigvals_only=True) with no back-solve. This is the argument BSE.solve already uses; the exciton twin was done in bug_audit_9.md (2.4 to 2.9 times on the full problem) and the magnon path was left. The saturated branch (_solve_resonant, n2=0) also takes eigenvectors that magnon_energies does not read.

Case: Equality checked on converged mean fields: honeycomb Neel, VJinteraction(U=3.0, V1=0.3, filling=0.5, mf="antiferro", nk=4), magnon_problems at Q=(0.13,0.27,0) in the acoustic (16+16), exchange (16+16) and all (64+64) channels; Lieb ferrimagnet, VJinteraction(U=3.0, filling=0.5, mf="ferro", nk=4), at Q=(0.2,0.1,0), acoustic (64+16) and exchange (16+64). Timing model: honeycomb 3x3 supercell held by a staggered exchange field 1.5, V=density_interaction(h, U=1.0), nk=4, channel="both", two blocks of 1296+1296.

Measured: Proposed equals current to 2e-14 in every case where the Cholesky succeeds (all finite-Q cases above); at Q=0 the Cholesky fails on the Goldstone mode and the current path must run. Call path: magnon_bands_tdhf -> magnon_energies -> _excitation_energies -> solve_pseudo_hermitian, once per block per q-point, nq times along a path. Cost per call now: eigh with vectors plus a triangular solve, both O(n^3) with n = n1+n2; after: eigvalsh after the same Cholesky, O(n^3) with a smaller prefactor and no back-solve. The diagonalization is nearly the whole call at the sizes the memory guard allows (n up to about 3900). No timing taken here; maxdiff 7e-15 at the small size.

Oracle: The current norm-based selection of _excitation_energies.

Verifier: The agent read _excitation_energies and solve_pseudo_hermitian: the magnon path takes every eigenvector and the triangular solve only to sort the modes by the norm. When the Cholesky of K = S M succeeds, x^dag K x = E x^dag S x with K positive, so the sign of the energy is the sign of the norm, and by Sylvester's law exactly n1 eigenvalues of L^dag S L are positive. The agent's own values-only lines give the branch of the current code on every case, and a third route (general eigensolver, branch by the norm of its vectors) agrees too. A saturated state has n2=0 and takes the Hermitian branch, where there is nothing to select, a negative energy included. At Q=0 the Cholesky fails on the Goldstone mode and the current path has to run. bug_audit_9.md did this for BSE.solve only (done in 2646e4c6) and does not mention the magnons. The timing script runs with AUDIT_SMALL=1 through the wrapper (exit 0, routes 'cholesky', maxdiff 7e-15) and the agent did not edit it; its full-size model is positive definite at the reduced meshes the agent checked. Values-only branch against _excitation_energies. Neel honeycomb, get_mean_field_hamiltonian(U=3, filling=0.5, mf='antiferro', nk=4), Q=(0.13,0.27,0): acoustic (16+16) 8.9e-15, exchange (16+16) 4.9e-15, all (64+64) 1.7e-14, lowest magnon 1.271140; the general eigensolver with the norm of its vectors agrees to 2.4e-14, 1.6e-14, 3.9e-14. Q=0: the Cholesky fails, fallback, lowest 0. Lieb lattice, U=3, mf='ferro', nk=4 (sz = -0.72, 0.44, -0.72), Q=(0.2,0.1,0): acoustic (64+16) 6.2e-15, lowest 0.235318; exchange (16+64) 1.6e-14, lowest 1.376932; general eigensolver 2.0e-14 and 3.0e-14. Saturated honeycomb (Kane-Mele 0.1, Zeeman 3, U=8): n2=0, eigvalsh against current 2.1e-14, lowest 4.888597. Saturated Hubbard chain, U=16, nk=20, Q=0.1: n2=0, lowest -0.045675 in both, 7.1e-15. Timing model at reduced meshes (staggered field 1.5, U=1 kernel): 2x2 supercell nk=4 (256+256), lowest eigenvalue of S M 2.966, values-only against current 3.1e-14; 3x3 supercell nk=2 (324+324), 2.889 and 4.4e-14.

Repair proposed: In _excitation_energies, attempt the Cholesky of S M once; when it succeeds take the upper n1 eigenvalues of L^dag S L with eigvals_only=True; when it raises LinAlgError run the current norm-based path. Let solve_pseudo_hermitian report the failure instead of running lg.eigvals, so that Q=0 does not pay a failed attempt and a general eigensolve before the current path, as the prototype does. Use eigvalsh in the n2=0 branch. Verifier's note: The prototype of the timing script pays a failed Cholesky and lg.eigvals before the current path when the state is unstable or at Q=0. In the repair the Cholesky should be tried once, in _excitation_energies or through a flag of solve_pseudo_hermitian that reports the failure, so that this case costs what it costs today.

Related record: none; bug_audit_9.md did the same for BSE.solve only

Timing script: `bse_3.py` (checked by the verifier: true).

## 68. optimization, medium: `topology.py` (chern_density builds and inverts four Green's functions per k-point and per energy, where one eigh per displaced k serves every energy)

Status (`topology-7`): confirmed by the verifier; the finder marked it candidate. Area `topology`, line 1294, `chern_density`.

chern_density loops over the nk^2 k-points and, for every energy, calls dOmega_dE_generator's f, which builds a new berry_green_generator and calls get_gk_gen(canonical_phase=True) five times: four Bloch builds at k+-dx and k+-dy, each with a Python list over the sites for the canonical phases and an inversion, and one more for the exact inverse. For a dense Hermitian Hamiltonian the four displaced Bloch matrices can be built and diagonalized once per k, and then G(z) = V (z-E)^-1 V^dag at all energies at once, with the same formula Tr[gI0 (A B - B A)], A = G(k+dx)-G(k-dx), B = G(k+dy)-G(k-dy). dOmega_dE_vertical (exact_at) and dOmega_dE_kmap have the same structure.

Case: geometry.honeycomb_lattice().get_hamiltonian() (spinful), add_haldane(0.05); topology.chern_density(h,nk=12,delta=0.1,es=np.arange(-3.5,3.5+1e-9,0.05),write=False), the snippet of quantum-geometry.md.

Measured: Call path: topology.chern_density -> parallel.pcall over nk^2 k-points -> per energy dOmega_dE_generator.f -> berry_green_generator -> 5 get_gk_gen calls and 4 inversions. Cost now nk^2*ne*(5 Bloch builds + 4 inversions); the guide figure uses nk=48 and 281 energies, 6.5e5 (k,e) pairs. After: nk^2*(5 Bloch builds + 4 eigh) plus one batched O(ne n^3) product per k. cs agrees to 3.5e-13 relative at the small size.

Verifier: chern_density calls fdomega(k=k,e=e) for every energy, and each call builds a berry_green_generator and evaluates the Green's function at four displaced k plus the exact inverse. The prototype evaluates the same finite-difference formula from four diagonalizations per k and agrees to rounding, including the factor -1 and the normalization 1/(2 pi N_k). It holds for a dense Hermitian Hamiltonian without operator; the exact_at route (dOmega_dE_vertical) has the same structure and is not in the prototype. Script at the small size (spinful honeycomb, add_haldane(0.05), delta=0.1, nk=4, 11 energies from -3.5 to 3.5): largest difference of cs relative to its maximum 3.5e-13. Runs with AUDIT_SMALL=1 through the wrapper, exit 0.

Repair proposed: For a dense Hermitian Hamiltonian, give dOmega_dE_generator a form that takes all the energies of es at once: per k build H(k) and H(k+-dx), H(k+-dy) with the canonical phase, diagonalize the four displaced ones, form G at every energy from the eigenbasis with one einsum, and take the trace of gI0 [A,B] batched over the energies, keeping the -1 of dOmega_dE_generator and the operator. chern_density, dOmega_dE_vertical and dOmega_dE_kmap then call it once per k. A sparse or non-Hermitian Hamiltonian keeps the present route.

Timing script: `topology_2.py` (checked by the verifier: true).

## 69. optimization, medium: `wanniertk/wannierpy/_engine/wannierise.py` (Python double loop over (k, b) pairs rotates the overlap matrices twice per conjugate-gradient iteration)

Status (`wannier-5`): confirmed by the verifier; the finder marked it candidate. Area `wannier`, line 273, `_rotate_u_and_m (also overlap.overlap_project, disentangle._rotate_m, _zmatrix, _womegai, slim_m)`.

Call path: get_wannier_hamiltonian, _wannierize_one_group, wannierpy.run, _engine.wannier_run, wann_main, _rotate_u_and_m, called twice per iteration (trial step and parabolic step) for up to num_iter=200 iterations. Each call runs num_kpts*nntot Python iterations of two num_wann x num_wann products, E(k)^dagger M(k,b) E(k+b). With nk=24 in 2D that is 576*8 pairs per call. overlap_project does the same loop once. The disentanglement repeats the pattern every iteration in _womegai and _zmatrix (each num_kpts*nntot products) and once in _rotate_m and slim_m. The prototype gathers E at nnlist-1 and does one batched matmul, with identical results. Cost: num_kpts*nntot Python-level products per call now, one vectorized call after, same flop count. The same gather works for _womegai and _zmatrix, since M_slim and U_opt are zero-padded beyond ndimwin.

Case: g=geometry.honeycomb_lattice().get_supercell(2); h=g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.5); h.get_wannier_hamiltonian(bands=[0,3], nk=24), default num_iter=200.

Measured: Call path and scaling as above; at the small size the batched rotation gives identical hoppings and spread (maxdiff 0). No timing taken on this machine.

Oracle: Current path, compared through the hoppings and the total spread.

Verifier: wann_main calls _rotate_u_and_m at three places per iteration (trial, parabolic and fallback step), and wannier_run calls overlap_project once, both through module names, so the patches of the script take effect; the script counts the same 67 rotate calls in both runs. The batched gather is the same product E(k)^dag M(k,b) E(k+b), and the hoppings and the spread come out identical. The gain is the Python overhead of num_kpts*nntot small products per call, with the same flop count. Script at the small size (2x2 honeycomb supercell from the geometry, dense, has_spin=False, add_sublattice_imbalance(0.5), bands=[0,3], nk=6, 36 k-points): 67 rotate calls in both runs, total spread 1.86319662 in both, largest difference of the hoppings and of the spread 0. Runs with AUDIT_SMALL=1 through the wrapper, exit 0, with a warm-up run.

Repair proposed: In _rotate_u_and_m: E=moveaxis(expq,-1,0); Mn = conj(swapaxes(E,1,2))[:,None] @ transpose(M,(3,2,0,1)) @ E[nnlist-1]; M_new = transpose(Mn,(2,3,1,0)). Do the same in overlap_project, and batch _womegai and the Z matrices of dis_extract over k with the zero-padded arrays. Verifier's note: The equality was checked without symmetries; the prototype keeps the present route for sym not None in overlap_project and symmetrizes the rotation as before in the rotate step.

Timing script: `wannier_5.py` (checked by the verifier: true).

## 70. optimization, medium: `wanniertk/wannierpy/_engine/kmesh.py` (kmesh_get searches the neighbours of every k-point over all 1331*num_kpts translated mesh points, quadratic in the number of k-points)

Built on 23 December 2026, `bug_audit_14.md` (speed-interacting-7).

Status (`wannier-6`): confirmed by the verifier; the finder marked it candidate. Area `wannier`, line 262, `kmesh_get`.

Call path: get_wannier_hamiltonian, _wannierize_one_group, wannierpy.setup, _engine.wannier_setup, kmesh_get, once per call and once more per cluster with auto_split_clusters. The loop at lines 259 to 267 calls _shell_bvectors for every k-point and chosen shell, and each call computes the distance from that k-point to all (2*5+1)^3 x num_kpts points of vkpp_all. The cost is O(1331*num_kpts^2*nshells), which dominates the setup of a 3D Wannierization (nk=12 in 3D is 1728 k-points, so about 4e9 distance evaluations per shell). On a regular mesh the neighbours of k are k+b with the b-vectors found at the first k-point. The prototype finds them once and maps k+b back to the mesh through a lookup of rounded fractional coordinates, which is O(num_kpts*nntot). The (b, k2, G) sets per k-point come out identical to the current ones.

Case: g=geometry.diamond_lattice_minimal(); h=g.get_hamiltonian(has_spin=False); k-mesh and padded lattice as get_wannier_hamiltonian builds them with nk=8 (512 k-points); kmesh_get(kpt, reciprocal_lattice(real_lattice)).

Measured: At the small size (nk=3) the prototype reproduces nnlist, nncell, bk and wb as sets per k-point (0 mismatches). No timing taken on this machine.

Oracle: Current kmesh_get, compared as sets of (b, k2, G, wb) per k-point.

Verifier: kmesh_get calls _shell_bvectors per k-point and shell against all translated mesh points, which is quadratic in the number of k-points, once per Wannierization and once more per cluster. The prototype finds the b-vectors at the first k-point and fills nnlist and nncell by a lookup, and gives the same sets per k-point on the 3D mesh. Script at the small size (diamond_lattice_minimal, has_spin=False, nk=3, 27 k-points, nntot 8): 0 mismatched (k2,G) pairs and 0 difference of bk and wb, compared as sorted sets per k-point. Runs with AUDIT_SMALL=1 through the wrapper, exit 0.

Repair proposed: Keep the shell search at k-point 0 (_find_shells, _choose_shells), collect the fractional b-vectors there, and build nnlist and nncell for all k-points by index arithmetic on the mesh (k+b mod 1 looked up on the mesh, G the integer part). bk is the same for every k-point, so neigh can be computed once. Verifier's note: The equivalence was shown on a 3D mesh only. The padded 1D and 2D meshes, with one k-point along the padding and self-neighbour b-vectors, are the case to add to the comparison before the repair, also because wannier-1 changes the weights there.

Timing script: `wannier_6.py` (checked by the verifier: true).

## 71. optimization, medium: `dos.py` (KPM DOS of a small cell: a stochastic trace with more tries than orbitals, k-point by k-point in Python)

Status (`kpm-dos-ldos-1`): confirmed by the verifier; the finder marked it candidate. Area `kpm-dos-ldos`, line 511, `dos_kpm`.

h.get_dos(mode="KPM") loops over the k-points in Python. At each one it builds H(k), draws ntries=20 random vectors and rebuilds the operator matrix in projected_generator, then runs 20 recursions. The default mesh is nk=100 for a cell of up to 4 sites, so 10^4 k-points in 2D. When the cell has N <= ntries orbitals, the exact trace over the N site vectors needs fewer recursions and has no noise. The block recursion of the KPM mean field (pairmomentsnumba.trace_moments) already computes it for every k-point in one call, one k-point per numba thread. This is not a tuned crossover: with no more orbitals than tries, the exact trace is cheaper and exact at any size. For N > ntries the stochastic path stays, and there default_kpm_nk already makes nk small, so the per-k overhead does not matter. A k-independent projector P keeps its exact form through the columns of P (factored_moments), since P has rank at most N.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(); h.add_rashba(0.3); h.add_exchange([0.1,0.2,0.3]); h.add_sublattice_imbalance(0.2) (4 orbitals). h.get_dos(mode="KPM", energies=np.linspace(-4,4,400), delta=0.01, scale=10, nk=100, random=False, write=False).

Measured: Call path: get_dos -> dos_kpm -> numk = nk^d iterations of f(k) -> kpm.pdos_moments -> projected_generator + random_trace (20 vectors, 2*npol moments, npol=1850 at the default delta), hit once per k-point. Cost now: numk*(Python overhead + ntries*npol*nnz). After: numk*N*npol*nnz in one batched call, 5 times less recursion work at N=4 and no per-k Python apart from building H(k). Under AUDIT_SMALL (nk=8, delta=0.1): current against the exact Jackson profile 9.8e-2 of the maximum (stochastic noise), proposed against exact 4e-15. The printed maxdiff of about 1e-1 is that noise of the current path.

Oracle: The exact Jackson profile of the eigenvalues on the same mesh.

Verifier: The call path is real: dos_kpm loops over the k-points in Python and calls kpm.pdos_moments, which draws ntries=20 random vectors per k-point (tdos_moments default), also for a cell of 4 orbitals. pairmomentsnumba.trace_moments gives the exact trace of every k-point in one call. open_items.md item 22 records only the sparse build. The timing script runs at the small size and compares both paths with the exact Jackson profile. Timing script at the small size (spinful honeycomb with Rashba 0.3, exchange [0.1,0.2,0.3], sublattice imbalance 0.2, 4 orbitals, nk=8, delta=0.1, npol=185): current against the exact Jackson profile of the eigenvalues 9.8e-2 of the maximum, proposed against exact 4.2e-15. The printed maxdiff of 1.0e-1 is the stochastic noise of the current path.

Repair proposed: In dos_kpm, when h.intra.shape[0] <= ntries: build the list of H(k)/scale and take pairmomentsnumba.trace_moments (or densitymatrix_kpm._pair_values_of for the card) over every k-point, then average and call moments_to_dos once, times N. For a projector, use factored_moments with its columns. Keep the stochastic path otherwise. Verifier's note: The default of dos_kpm is random=True, random k-points, and the exact trace should keep that choice. H(k) is still built once per k-point in Python. The test N <= ntries is not a tuned threshold, but it is a branch on the size, so the maintainer may prefer the exact trace whenever no stochastic vectors are asked for. A projector needs the factored form.

Related record: open_items.md item 22 records the cost of the 2-site cell at the default nk (10.5 to 12.7 s), as a consequence of the sparse build only. chebyshev_methods.md notes that for a few thousand sites the exact trace is the cheaper route (Chern marker). Neither proposes this.

Timing script: `kpm-dos-ldos_1.py` (checked by the verifier: true).

## 72. optimization, medium: `ldos.py` (dos_site in its default mode inverts the full matrix at every energy to read one site)

Status (`kpm-dos-ldos-5`): confirmed by the verifier; the finder marked it candidate. Area `kpm-dos-ldos`, line 99, `dos_site_ed`.

ldos.dos_site(h, i), whose default is mode="ED", calls ldos0d at each of the ne energies (500 by default). Each call inverts the dense N x N matrix (e + i delta - H), keeps the diagonal of every site and resums it, only to read site i. One eigh gives every energy: LDOS_i(E) = sum_n w_n delta/((E-E_n)^2+delta^2)/pi, with w_n = |psi_n|^2 summed over the orbitals of site i.

Case: g = geometry.honeycomb_lattice().get_supercell(12); g = g.set_finite(); h = g.get_hamiltonian(); h.add_exchange([0.,0.,0.2]); h.add_rashba(0.1); h.turn_dense() (288 sites, 576 orbitals). ldos.dos_site(h, i=96, mode="ED", energies=np.linspace(-1,1,500), delta=0.01).

Measured: Call path: dos_site -> dos_site_ed -> ne calls of ldos0d -> algebra.inv(N x N) + full2profile, hit once per energy. Cost O(ne N^3) now, O(N^3 + ne N) after. Under AUDIT_SMALL (36 orbitals) maxdiff 3e-14.

Verifier: dos_site_ed calls ldos0d at every energy, and ldos0d inverts the dense N x N matrix and resums the whole diagonal to read one site. One eigh gives the same Lorentzian sum. No record covers it. Timing script at the small size (3x3 honeycomb flake, spinful, exchange [0,0,0.2], Rashba 0.1, 36 orbitals, 500 energies, delta=0.01): maxdiff 3.1e-14 on a largest LDOS of 2.67.

Repair proposed: In dos_site_ed: diagonalize h.intra once with algebra.eigh, take the weight of every level on the orbitals of site i, and form the Lorentzian sum at all the energies as one matrix-vector product. Verifier's note: Keep the resummation of full2profile, which sums the four Nambu components of a site.

Timing script: `kpm-dos-ldos_5.py` (checked by the verifier: true).

## 73. optimization, medium: `dos.py` (autodos computes the same deterministic DOS three times)

Status (`kpm-dos-ldos-2`): confirmed by the verifier; the finder marked it candidate. Area `kpm-dos-ldos`, line 616, `autodos`.

autodos(auto=True) first calls dos() only to read its energies. Then random_integrate calls it twice more. On the default uniform mesh (random=False) the second call equals the first, so the loop stops after it with the same result, and the k-mesh has been diagonalized and broadened three times for one DOS. examples/3d/cubic, diamond, diamond_AF and hyperhoneycomb call it with nk=100, which is 10^6 k-points.

Case: g = geometry.cubic_lattice(); h = g.get_hamiltonian(); h.turn_dense(); dos.autodos(h, nk=60, auto=True, delta=0.1, energies=np.linspace(-6,6,1000), write=False), against dos.dos(h, nk=60, delta=0.1, energies=..., write=False).

Measured: A counter on dos.dos shows 3 calls per autodos on the deterministic mesh, and the result equals one call exactly (maxdiff 0). Each call is nk^3 diagonalizations plus a Lorentzian sum over 2*nk^3 levels and 1000 energies, so the ratio is 3 at any size.

Verifier: autodos calls dos() once for the energies, and random_integrate calls it once before its loop and once inside. dos_kmesh has random=False by default, so the second value equals the first and the loop stops after three identical calculations. The four 3D examples call it with nk=100. Timing script at the small size (cubic lattice, nk=10, delta=0.1, 1000 energies): autodos against one dos() call, maxdiff exactly 0.

Repair proposed: Take x from kwargs["energies"] (or the default energies) instead of a full call. When the mesh is deterministic (random falsy and no ks), return a single dos() call. Keep random_integrate only for random=True. Verifier's note: The test for a deterministic mesh has to read the mode too. With mode="KPM" the default is random=True and the trace is stochastic, so random_integrate still has a purpose there.

Timing script: `kpm-dos-ldos_2.py` (checked by the verifier: true).

## 74. optimization, medium: `ldos.py` (multildos in its default mode loops in Python over every eigenvector of every k-point)

Status (`kpm-dos-ldos-3`): confirmed by the verifier; the finder marked it candidate. Area `kpm-dos-ldos`, line 740, `_multi_ldos_diagonalization`.

h.get_multildos() in its default mode (diagonalization, grid, nk=100) diagonalizes the k-points in batches of 64 with peigh_bloch. Then it calls get_density(iw,k) and appends to Python lists once per eigenvector, nk^d*N times, extends the eigenvalue list one number at a time, and turns a list of nk^d*N small arrays into one array. |V|^2 of a whole batch is one array operation, and with an operator with a matrix A it is np.real(conj(V)*(A@V)).

Case: g = geometry.honeycomb_lattice().get_supercell(4); h = g.get_hamiltonian(has_spin=False); h.add_sublattice_imbalance(0.1); h.add_onsite(lambda r: 0.05*np.cos(r[0])) (32 orbitals). h.get_multildos(energies=np.linspace(-1,1,100), nk=100, delta=0.01, write=False, verbose=False).

Measured: Call path: multi_ldos -> multi_ldos_tb -> _multi_ldos_diagonalization, hit nk^d*N times per call (3.2e5 Python calls at N=32, nk=100). The diagonalization is already batched. Cost now: O(nk^d N) Python-level numpy calls. After: a few array operations per batch of 64 k-points. Under AUDIT_SMALL maxdiff 1.1e-16.

Verifier: _multi_ldos_diagonalization diagonalizes in batches of 64 k-points and then calls get_density and appends once per eigenvector, and extends the eigenvalue list one number at a time. The squared modulus of a batch is one array operation. No record covers it. Timing script at the small size (2x2 honeycomb supercell, spinless, sublattice imbalance 0.1, onsite 0.05 cos(x), 8 orbitals, nk=10, 100 energies): maxdiff 1.1e-16 on a largest LDOS of 1.675.

Repair proposed: Per batch: evals.append(es.reshape(-1)) and ds.append(np.transpose(|vs|^2, (0,2,1)).reshape(-1,N)), with the matrix of the operator when it has one. Keep the per-vector call only for an operator without a matrix (k-dependent or not linear). Verifier's note: The prototype covers operator=None only. An operator with a matrix can take A@V per batch, and one without a matrix keeps the loop.

Timing script: `kpm-dos-ldos_3.py` (checked by the verifier: true).

## 75. optimization, medium: `embedding.py` (The outer supercell of an embedding inverts two N x N matrices per energy for a defect of one cell)

Status (`green-embedding-transport-6`): confirmed by the verifier; the finder marked it candidate. Area `green-embedding-transport`, line 556, `get_gf_exact (with green.supercell_selfenergy, src/pyqula/green.py line 401)`.

With nsuper>1, get_gf_exact takes the bulk Green's function g of the supercell, inverts it in green.supercell_selfenergy to form the selfenergy, and inverts again in embedding._dyson. N is the dimension of the supercell, 722 for the honeycomb nsuper=19 of the README vacancy. The defect changes only the block of the central cell, V = ms - intrasuper, so G = (g^-1 - V)^-1 = g + g[:,c] (1 - V_cc g_cc)^-1 V_cc g[c,:], exactly, at a cost N^2 n_c. bug_audit_9.md finding 78 found the k-integral a small part of the nsuper=19 LDOS call; these two inversions are most of the rest.

Case: g = geometry.honeycomb_lattice(); h = g.get_hamiltonian(has_spin=False).get_dense(); hm = h.copy(); hm.add_onsite(100 on site 0), a vacancy; eb = embedding.Embedding(h, m=hm); eb.get_gf(energy=E, delta=1e-2, nsuper=19) for E = 0.3 and 0.9.

Measured: Call path: Embedding.get_ldos, get_gf, multildos, get_didv_all with nsuper -> get_gf_exact -> green.supercell_selfenergy (inversion of g, N x N) -> _dyson (inversion, N x N), once per energy and once per energy of a sweep or a map. Cost 2 N^3 now, N^2 n_c + n_c^3 after, with n_c = 1 for the vacancy and N = 2 nsuper^2 on the honeycomb. The prototype agrees with get_gf to 1.4e-15 relative at nsuper=3 and 5.1e-15 at nsuper=19.

Verifier: get_gf_exact with nsuper>1 calls green.supercell_selfenergy, which inverts g to form the selfenergy, and _dyson inverts again. V = ms - intrasuper lives on the central block only, so the low-rank Dyson step is exact. The prototype reads the support of V from the matrices, so it also holds when the Embedding itself is built with nsuper. The agent's own cases. Spinful chain with Rashba and exchange, m the onsite matrix of 3 cells with an onsite and a complex bond defect, outer nsuper=3 (N=18, support of V 3 orbitals): relative difference to get_gf 1.0e-15 at E=0.3 and 7.8e-16 at E=-1.1. Spinful honeycomb with Rashba 0.2 and a magnetic defect on one site, gf_mode renormalization, nk=40, delta=5e-2: 7.5e-16 at nsuper=2 (N=16) and 1.4e-15 at nsuper=3 (N=36). The timing script at the small size (vacancy, nsuper=3) gives 1.4e-15.

Repair proposed: In get_gf_exact for nsuper>1, take g from greentk.supercell.supercell_green without forming the selfenergy, and apply the Dyson equation on the rows of the defect cell as above. get_gf_exact_batch can do the same.

Timing script: `green-embedding-transport_2.py` (checked by the verifier: true).

## 76. optimization, medium: `embeddingtk/embedded.py` (Embedded_Hamiltonian.get_kdos rebuilds the Bloch generator at every k-point and energy)

Status (`green-embedding-transport-7`): confirmed by the verifier; the finder marked it candidate. Area `green-embedding-transport`, line 231, `get_kdos`.

f(e,k) calls self.H.get_gk_gen(delta) at every point, which builds the Bloch generator through get_multicell, a copy of the Hamiltonian. It evaluates the selfenergy, which does not depend on k, at every k. And it inverts three times, inv(inv(inv(z - H_k)) - Sigma). One generator, the Bloch matrices of the path built once with hk_matrix_batch, the selfenergy once per energy and one batched inversion of z - H_k - Sigma per energy give the same map. examples/embedding/embedded_ribbon calls it.

Case: g = geometry.honeycomb_zigzag_ribbon(10); h = g.get_hamiltonian(), 80 orbitals; selfe = embedding.get_selfenergy_from_potential(h, potentials.edge_potential(g), mode="metal"); eb = embedding.embed_hamiltonian(h, selfenergy=selfe); eb.get_kdos(energies=40 energies in [-1,1], kpath=every second point of the default path, 200 points, delta=1e-2, write=False).

Measured: Call path: Embedded_Hamiltonian.get_kdos -> embedded.get_kdos -> f(e,k) at every (k,E) -> get_gk_gen -> multicell.hk_gen -> get_multicell copy, plus three n x n inversions. Cost N_k N_E (copy + 3 n^3) now, N_k Bloch matrices plus N_E N_k n^3 in batched inversions after. The prototype agrees to 2.4e-13 at the small size and 8.0e-13 at the full size.

Verifier: embedded.get_kdos calls self.H.get_gk_gen inside f(e,k), so the generator is rebuilt at every point, the selfenergy is called with no k at every k, and three inversions are taken. inv(inv(G0) - Sigma) is inv(z - H_k - Sigma). No record covers it. Timing script at the small size (zigzag ribbon of width 3, spinful, 24 orbitals, edge selfenergy in mode metal, 40 k-points and 10 energies, delta=1e-2): maxdiff 2.4e-13.

Repair proposed: Build hk = self.H.get_hk_gen() once, the Bloch matrices of the path with hk_matrix_batch, the selfenergy once per energy, and invert z - H_k - Sigma once per point, batched over k.

Timing script: `green-embedding-transport_3.py` (checked by the verifier: true).

## 77. optimization, medium: `operators.py` (The 1D velocity operator rebuilds dH/dk for every eigenvector)

Status (`operators-spectra-7`): confirmed by the verifier; the finder marked it candidate. Area `operators-spectra`, line 545, `get_velocity (1D branch)`.

In 1D get_velocity returns a function f(w,k) that calls current.current_operator(h)(k) every time it is applied. That call is a loop over the hoppings that builds the N x N derivative. The registry wraps f as a user function (columns=False). So get_bands applies it once per state in expectation_columns, and once per column of every degenerate level in degenerate.resolve. The 2D velocity and the valley operators already keep the matrix of the last kpoint.

Case: geometry.honeycomb_zigzag_ribbon(20) (80 sites), has_spin=True, add_kane_mele(0.05); h.get_bands(kpath=100 points along k1,operator="velocity"). The same holds for "current", and for get_kdos_bands(mode="ED") with these operators.

Measured: Call path: get_bands_nd -> operator_rows -> degenerate.resolve._apply_columns and Operator.expectation_columns -> braket -> f -> current.derivative. Per kpoint there are about N builds of an N x N matrix, 2N on a ribbon where every level is a doublet. Each build is O(n_hop N^2), and there are N matrix-vector products on top. That is O(N^3) in a Python loop of N iterations per kpoint. Proposed: one build per kpoint and one product with the N x N block, O(n_hop N^2 + N^3) in BLAS-3. The prototype agrees with the current path within 2.2e-15 at the small size.

Verifier: The 1D branch of get_velocity returns a function that calls current.current_operator(h)(k) at every application, and the registry wraps it with columns=False, so get_bands builds dH/dk once per state. The 2D branch already keeps the matrix of the last k-point. "current" is the same function. Timing script at the small size (zigzag ribbon of width 3, spinful, Kane-Mele 0.05, 24 orbitals, 8 k-points): energies and velocities agree to 2.2e-15.

Repair proposed: Keep (k, dH/dk) of the last kpoint in the closure, as the 2D branch does. Return Operator(f) with columns=True, since vk(k)@w already acts on a block of columns. Verifier's note: Operator(f) is linear by default, so setting columns=True is enough for the batched route, as the prototype does.

Timing script: `operators-spectra_7.py` (checked by the verifier: true).

## 78. optimization, medium: `fermisurfacetk/spinsplitting.py` (The spin-splitting routines diagonalize the two spin blocks kpoint by kpoint in Python)

Status (`operators-spectra-8`): confirmed by the verifier; the finder marked it candidate. Area `operators-spectra`, line 202, `spin_splitting_vs_energy, average_spin_splitting, spin_splitting_density`.

average_spin_splitting, spin_splitting_density and spin_splitting_vs_energy copy h twice with remove_spin. Then they call algebra.eigvalsh on each spin block in a Python loop over the k-mesh. spin_splitting_vs_energy defaults to nk=100, which is 10^4 kpoints in 2D, so 2x10^4 generator calls and LAPACK calls. htk.eigenvectors.peigvalsh_bloch_spin_blocks returns the eigenvalues of both spin blocks on the whole mesh in one batched call. It does the Bloch sum as one product, and it checks that the spin blocks do not couple.

Case: geometry.honeycomb_lattice().get_supercell(3), has_spin=True, add_exchange([0,0,0.3]), onsite 0.2*cos(1.3x+0.7y); fermisurfacetk.spinsplitting.spin_splitting_vs_energy(h,nk=100)

Measured: Call path: h.get_average_spin_splitting, h.get_spin_splitting_density and spin_splitting_vs_energy -> two remove_spin copies -> per kpoint two hk(k) calls and two algebra.eigvalsh calls. Both paths cost O(nk^d N^3) in the diagonalization. The current one adds 2 nk^d Python iterations with their per-call overhead and two Hamiltonian copies. The proposed one is one batched numba call. At the small size the prototype gives the same energies and splittings, with zero difference.

Verifier: average_spin_splitting, spin_splitting_density and spin_splitting_vs_energy all copy h twice with remove_spin and call algebra.eigvalsh twice per k-point in a Python loop. peigvalsh_bloch_spin_blocks returns both spin blocks of the whole mesh. Timing script at the small size (honeycomb cell, spinful, exchange [0,0,0.3], onsite 0.2 cos(1.3x+0.7y), nk=10): energies and binned splittings agree with maxdiff exactly 0.

Repair proposed: es = peigvalsh_bloch_spin_blocks(h.get_hk_gen(),ks); eup = np.sort(es[0],axis=1); edn = np.sort(es[1],axis=1), in all three routines, after check_collinear. Verifier's note: require_spin_blocks has its own tolerance (limits.degeneracy_tolerance) and its message speaks of collinear=True. check_collinear has its own tol= argument. Take the blocks after check_collinear, or pass a fitting what= and keep the tol of the caller.

Related record: none (section 2.1 of audit_open_decisions.md and bug_audit_2.md cover the normalization only)

Timing script: `operators-spectra_8.py` (checked by the verifier: true).

## 79. optimization, medium: `specialhopping.py` (tij=[t1,t2,...] builds a dense N x N matrix per cell with an all-pairs loop, also for a sparse Hamiltonian)

Status (`geometry-builders-10`): confirmed by the verifier; the finder marked it candidate. Area `geometry-builders`, line 486.

Call path: g.get_hamiltonian(tij=[t1,t2,...]) sets mgenerator = distance_hopping_matrix(ts,ds) and goes to multicell.parametric_matrix, which evaluates it on the cell 0 and on every forward cell within the last shell. distance_hopping_matrix allocates a dense N x N complex array and distance_hopping_matrix_jit loops over all N^2 pairs and all shells. parametric_matrix keeps the dense matrices of all cells (through parallel.pcall) and g2h turns them sparse only at the end. On a large supercell, the case where the Hamiltonian is sparse, this is 16 N^2 bytes per cell held at once (1.6 GB per cell at N=10^4 sites, about 9 cells in 2D) and N^2 x nshell distance checks per cell. After: one KD-tree query per cell within the last shell and a sparse matrix built from the pairs found, linear in N in time and memory.

Case: g = geometry.honeycomb_lattice().get_supercell(40) (3200 sites); h = g.get_hamiltonian(tij=[1.0,0.1,0.05],has_spin=False,is_sparse=True).

Measured: Call path above, hit once per Hamiltonian built from a list of shells and by NNG generators. Scaling now O(N^2) time and memory per cell, after O(N). With AUDIT_SMALL (32 sites) the prototype reproduces every cell with maxdiff = 0.

Oracle: The hopping dictionary of the current build.

Verifier: distance_hopping_matrix fills a dense N x N matrix per cell with an all-pairs numba loop. multicell.parametric_matrix keeps the dense result of every cell from parallel.pcall before g2h makes them sparse, so all the dense cells are held at once. The KD-tree prototype uses the same |d^2-ds^2|<1e-4 shell test, with the last shell winning. The agent added a warm-up call to the script. AUDIT_SMALL=1, honeycomb 4x4 supercell (32 sites, 9 cells), tij=[1.0,0.1,0.05], is_sparse=True: maxdiff = 0.000e+00. Before its warm-up the small 'current' was 1.346 s (numba compile), after it 0.007 s. No timing taken here.

Repair proposed: Give distance_hopping_matrix a KD-tree path: pairs from cKDTree(r1).sparse_distance_matrix(cKDTree(r2),ds[-1]+1e-3), each assigned to its shell with the same |d^2-ds^2|<1e-4 test (last shell wins, as the jit loop), returned as a sparse matrix when the Hamiltonian is sparse. The cut of g2h makes the result identical.

Timing script: `geometry-builders_3.py` (checked by the verifier: true).

## 80. optimization, medium: `latticegas.py` (Lattice-gas and Ising Metropolis loops run in Python with O(N) work per trial)

Status (`leaves-2`): confirmed by the verifier; the finder marked it candidate. Area `leaves`, line 348, `optimize_discrete (also optimize_grand_canonical, latticeising.optimize_ising, optimize_ising_conserved)`.

optimize_discrete is a Python loop over ntries. Each trial copies x, O(N), and each of its one to three swaps builds two boolean masks inds[x==vals[0]] and inds[x==vals[1]], O(N), around the numba swap_delta_energy, O(degree). Its docstring says O(degree) per swap, and the docstring of optimize_energy_multistart says each anneal is a full numba loop, which it is not. optimize_ising_conserved has the same masks; optimize_grand_canonical and optimize_ising have the Python overhead per trial only. Every routine of the two models (optimize_energy, anneal, the multistart, the temperature scans of the examples) runs through these loops. The prototype runs the whole chain in one numba function. To reproduce the same chain trial by trial it keeps an O(N) scan inside numba for the pick (maxdiff 0 with the same uniform numbers). Lists of empty and occupied sites updated on every swap would give O(1) picks, with another chain of the same distribution. numba draws from its own generator, so a seed has to be passed in for reproducibility.

Case: examples/latticegas/optimize: triangular lattice, supercell.turn_orthorhombic, get_supercell(10) (200 sites), filling 1/3, add_interaction(Jij=[1.,1.,0.]), 1e5 + 20 x 1e4 trials. Timing script: get_supercell(20) (800 sites), temp=0.5, 2e5 trials.

Measured: Call path LatticeGas.optimize_energy / anneal / optimize_energy_multistart -> optimize_discrete, one Python iteration per trial. Cost per trial now O(N) plus Python overhead, after O(degree) inside numba (O(N) scan kept in the prototype). Prototype trajectory identical to the current one (maxdiff 0) at the small size.

Oracle: energy trajectory and final configuration of the current loop fed the same uniform numbers

Verifier: optimize_discrete is a Python loop over the trials. Each trial copies x and builds two O(N) boolean masks per swap, around the O(degree) numba energy change. The prototype chain, fed the same uniform numbers, reproduces the trajectory. It assumes the two values are 0 and 1, which holds for the lattice-gas density, since vals = np.unique(x0). AUDIT_SMALL=1: triangular lattice made orthorhombic, get_supercell(4) (32 sites), filling 1/3, 3000 trials at temp=0.5. Energy trajectory and final configuration have maxdiff = 0.000e+00. No timing taken here.

Repair proposed: Move the loop of optimize_discrete, and of the three sibling loops, into a numba function as in the prototype, with the checkpoints passed as a sorted array of steps and the patience test inside the loop; keep index lists of the two values for O(1) picks, and take a seed argument.

Related record: none (bug_audit_9.md item 36 is get_nnc, item 7 the classical local energy)

Timing script: `leaves_2.py` (checked by the verifier: true).

## 81. optimization, medium: `dos.py` (dos.autodos(auto=True) computes the same deterministic DOS three times)

Status (`backends-5`): confirmed by the verifier; the finder marked it candidate. Area `backends`, line 616, `autodos, with integration.random_integrate`.

autodos defines f() = dos(h, write=False, **kwargs)[1] and hands it to integration.random_integrate, which calls f until two running means agree. The DOS on the uniform mesh (random=False is the default of dos_kmesh) is the same at every call, so the running means agree exactly at the first check and the loop stops after two calls. With the call made only to read the energies, the DOS is computed three times for the number one call gives. The 3D examples cubic, hyperhoneycomb, diamond and diamond_AF call autodos(h, nk=100, auto=True), so each pays three diagonalizations of 10^6 k-points.

Case: g = geometry.diamond_lattice(); h = g.get_hamiltonian(); dos.autodos(h, nk=40, auto=True, delta=0.1, energies=np.linspace(-6.,6.,1000), write=False) against dos.dos(h, nk=40, delta=0.1, same energies, write=False).

Measured: Call path autodos -> dos (for the energies) -> random_integrate -> f twice: three diagonalizations of the nk^3 mesh and three Lorentzian sums now, one of each after, a factor 3 independent of size. The small check gives identical arrays (maxdiff 0).

Oracle: dos.dos with the same arguments

Verifier: dos_kmesh uses a uniform mesh by default (random=False), so the f handed to random_integrate is deterministic. random_integrate then stops at its first comparison: with y the same every call, diff = y - 2y/2 = 0. So autodos computes the DOS three times for the number one call gives. diamond_lattice(), nk=8, delta=0.1, 200 energies in [-6,6]. Two dos.dos calls agree to 0.0, and autodos(auto=True) agrees with one dos call to 0.0. Timing script with AUDIT_SMALL=1 (512 k-points): maxdiff = 0.000e+00. No timing taken here.

Repair proposed: Compute (x,y) with one call. If a stochastic average over random k-points is what auto=True meant, pass random=True to f and keep random_integrate; otherwise drop the loop.

Timing script: `backends_5.py` (checked by the verifier: true).

## 82. optimization, low: `scftk/spinspin.py` (The Nambu mean field of VJinteraction repeats the sector extraction, the Nambu build and the Hermiticity check once per channel)

Status (`scf-core-4`): confirmed by the verifier; the finder marked it candidate. Area `scf-core`, line 1580, `_run_anisotropic_scf.compute_mf (Nambu branch, through superscf.get_mf_bdg)`.

Call path: VJinteraction -> _run_anisotropic_scf -> f -> compute_mf -> _decouple -> densitydensity.get_mf -> superscf.get_mf_bdg, once per iteration and once more in the energy tail. On a Nambu Hamiltonian with J1 and U or V1 there are four active channels (z, x, y and vd). Each call to get_mf_bdg extracts the electron and the anomalous sector of every direction of the Nambu density matrix (two reorders per direction) and builds a Nambu matrix per direction. It then runs MultiHopping.is_hermitian, which takes the dagger of every direction, subtracts and takes a norm. The x and y channels also rotate the whole Nambu density matrix and mean field, and three MultiHopping sums copy every direction. Per iteration this is 8*nd sector extractions, 4*nd Nambu builds, 4 Hermiticity checks and 3 dictionary sums, with nd the number of directions. The spin rotation is block diagonal in the electron|hole order, so it commutes with the extraction, and the electron-hole image of the anomalous block commutes with an SU(2) rotation. So the sectors can be extracted once (2*nd), rotated as half-size matrices, decoupled per channel with get_mf_normal and get_mf_anomalous, summed as plain arrays and symmetrized once. Each Nambu matrix is then built once (nd builds), with one Hermiticity check. The scaling stays O(n_channels * nd * (4n)^2), and the constant of the extraction, build and check part drops by about the number of channels. On a small cell the mean-field step is of the same order as the density matrix of the iteration, which is where this shows.

Case: geometry.honeycomb_lattice().get_supercell(3), spinful, add_rashba(0.2), add_exchange([0.1,0.2,0.3]), add_onsite(0.3), add_swave(0.3); channels from spinspin._build_v with J1+J1z=0.8, J1+J1x=0.9, J1+J1y=0.15 and spinspin._build_density_v with V1=-0.5, U=-1.0; the density matrix h.get_density_matrix(ds=..., nk=4).

Measured: Not timed here. The prototype reproduces the current mean field to maxdiff=7.8e-18 at the small size (2-site honeycomb, distinct J1x, J1y, J1z). Timing script to be run on the cluster.

Verifier: The call path is real: on a Nambu Hamiltonian compute_mf of spinspin._run_anisotropic_scf calls densitydensity.get_mf, hence superscf.get_mf_bdg, once per active channel, and each call extracts the two sectors of every direction, builds the Nambu matrices and runs MultiHopping.is_hermitian. The prototype gives the same mean field on a generic case. The gain is a constant factor of the mean-field step only, so opt-low is right. Not recorded. Timing script at the small size (2-site honeycomb cell, Rashba 0.2, exchange [0.1,0.2,0.3], onsite 0.3, swave 0.3, three different exchange channels plus U and V1, density matrix at nk=4): maxdiff 7.8e-18 between the current path and the prototype. The density matrix is a generic test: the anomalous block between the two sites has four different nonzero entries (0.0149, -0.0140, -0.0035, 0.0088), so singlet and triplet parts are both there, norm of the anomalous sectors 0.262. The script has a warm-up and runs with AUDIT_SMALL=1 through the wrapper. Its reference is a hand copy of the closure compute_mf, which the agent compared with the source line by line. Severity by the verifier: opt-low.

Repair proposed: In compute_mf, for has_eh: extract dme and dma once from dm_lab; for each active channel rotate the two sectors with _rot_dm, take densitydensity.get_mf_normal and superscf.get_mf_anomalous, rotate back with _rot_dict and add into plain dictionaries; call enforce_eh_symmetry_anomalous once and build_nambu_matrix once per direction, with one Hermiticity check at the end. The same applies to the sparse engine (sparsemeanfield.get_mf_bdg) and to compute_mf(scf.dm) in the energy tail. Verifier's note: The prototype keeps one Hermiticity check at the end; keep it, since it is the only guard on the result. The symmetrization of the anomalous part is linear, so doing it once on the sum is exact.

Timing script: `scf-core_4.py` (checked by the verifier: true).

## 83. optimization, low: `kondotk/cotunneling.py` (The cotunneling dI/dV loops in Python over the k-mesh, 8000 iterations at the default nk=20 in 3D)

Status (`kondo-anderson-3`): confirmed by the verifier; the finder marked it candidate. Area `kondo-anderson`, line 158, `cotunneling_didv`.

cotunneling_didv runs a Python loop over every k-point of kmesh(dim, nk). At each point it builds the Bloch matrix through the generator, densifies it and diagonalizes it (the half block when spin-degenerate). It then evaluates a Lorentzian on the padded energy grid for the states of that k and does three small matrix products. The arithmetic per k is small for a cell of a few Kondo pairs, so in 3D the Python iteration dominates. The whole mesh can be done at once: hk_matrix_batch for all k, a batched eigh of the half block, the weights wcc, wff and wcf as (k, pair, state) arrays, and one chunked matrix product of the flattened weights with the Lorentzians of all states of the mesh. Same arithmetic, same result.

Case: hc = geometry.cubic_lattice().get_hamiltonian(has_spin=True); h = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=2.0, nk=4, T=0.05, mf=(0.5, 0.0), filling=0.3); h.get_cotunneling_didv(nk=20, T=0.01, delta=1e-2, ne=400).

Measured: Call path: KondoLatticeHamiltonian.get_cotunneling_didv -> cotunneling.cotunneling_didv -> one Python iteration per k-point: hkgen(k), algebra.todense, pairs.pair_weights (eigh), the Lorentzian array of shape (ne + 2 pad, n) and three products. It runs Nk times per call: 400 in 2D and 8000 in 3D at the default nk=20. Now Nk Python iterations of O(n**3 + ne*n*npairs). After: the same O(Nk*(n**3 + ne*n*npairs)) in batched numpy with no Python loop over k. The gain is for small cells in 2D and 3D; for a cell of hundreds of pairs eigh dominates and nothing changes. At the small size the prototype agrees with the current path to 4e-14. No timing was taken on this machine.

Oracle: The prototype in the timing script reproduces cotunneling_didv (energies and dI/dV) to 4e-14.

Verifier: cotunneling_didv loops in Python over every k-point, with one generator call, one todense, one eigh of a few orbitals, one Lorentzian array and three products per point, 8000 times at the default nk=20 in 3D. The batched prototype does the same arithmetic and gives the same spectrum, also when the two spins differ. The gain is for small cells only. Not recorded. Timing script at the small size (cubic Kondo lattice, J=2, filling 0.3, mean field at nk=4 and T=0.05, dI/dV at nk=6, T=0.01, delta=0.01, ne=400): maxdiff 4.2e-14 on energies and dI/dV. The script only runs a spin-degenerate state, so the agent ran its prototype on states with add_zeeman([0,0,0.3]) before the loop, which are not spin degenerate: square lattice at nk=7 maxdiff 3.4e-13, cubic at nk=5 maxdiff 3.2e-13, on spectra of size 7 to 10. The agent added one warm-up call of both paths at nk=2 before the timed calls, since the current path ran first; the script runs with AUDIT_SMALL=1 through the wrapper. Severity by the verifier: opt-low.

Repair proposed: Build all Bloch matrices with htk.eigenvectors.hk_matrix_batch and diagonalize them in one batched eigh, of the half block when pairs.is_spin_degenerate(h). Form the weights as (k, pair, state) arrays and accumulate the spectra as W[:, :, chunk] @ lorentzian(egrid, E[chunk]).T over chunks of the flattened states. The thermal convolution and the energy grid stay as they are. Verifier's note: The energy grid comes from the first k-point in both paths; keep that, or the two will differ. The chunk of the Lorentzian product bounds the memory and should stay.

Related record: none (kondo_tunneling.md records the half block, not the k-loop)

Timing script: `kondo-anderson_1.py` (checked by the verifier: true).

## 84. optimization, low: `multicell.py` (The repetition supercell builder loops in Python over every cell and every hopping)

Status (`core-hamiltonian-5`): confirmed by the verifier; the finder marked it candidate. Area `core-hamiltonian`, line 270, `supercell_hamiltonian`.

supercell_hamiltonian loops over the n1*n2*n3 cells and, inside, over the hoppings of the unit cell, with a list comprehension, a floor division, np.max and a tuple per iteration, before it concatenates the COO entries. A 150x150 honeycomb supercell is 22500 cells times 9 directions, about 2e5 Python iterations. The same scatter written per hopping with numpy over all cells (target cells, supercell vectors by floor division, a np.unique on them) has no Python loop over cells and gives the same matrices. It runs once per get_supercell, on the supercells of 1e4 to 1e5 cells that a KPM or disorder calculation builds. Now O(n*nhop) Python iterations, proposed O(nhop) numpy calls over n cells. The prototype has no range cut, so it is also the fix of core-hamiltonian-1.

Case: h = geometry.honeycomb_lattice().get_hamiltonian() (spinful, first neighbors); h.get_supercell([150,150]) against the vectorized prototype, both including the geometry supercell and the copy of h

Measured: call path h.get_supercell(n) -> multicell.supercell_hamiltonian, once per call, n1*n2*n3*nhop Python iterations. The prototype gives the same matrices in every direction (maxdiff 0 at the small size). Both timed paths include the geometry supercell and a deepcopy of h. No timing taken here.

Oracle: the current builder as reference, matrix by matrix in every supercell direction

Verifier: supercell_hamiltonian loops in Python over every cell of the supercell and, inside, over every hopping of the unit cell, with a list comprehension, a floor division and a tuple per step. It is called once per h.get_supercell with a number or a vector. The prototype scatters each hopping over all cells with numpy and gives the same matrices where the range cut does not act. Not recorded. Timing script at the small size (honeycomb, spinful, first neighbors, [6,6] supercell, dimension 144, 5 directions in both): maxdiff 0 over every supercell direction. The agent added one warm-up call of both paths on a [2,2] supercell before the timed calls: without it the first call of the current path carried the lazy imports and looked about 30 times slower at the small size than after the warm-up. The script runs with AUDIT_SMALL=1 through the wrapper. Severity by the verifier: opt-low.

Repair proposed: Replace the double loop by a loop over the hoppings with numpy over all cells, as in the prototype, with no range cut. Verifier's note: The prototype has no range cut, so it equals the present builder only for hoppings within 3 supercells; on a long-range hopping it gives the right matrices and the present one does not (core-hamiltonian-1). The prototype also keeps blocks whose sum is below 1e-6, which the present builder drops.

Timing script: `core-hamiltonian_1.py` (checked by the verifier: true).

## 85. optimization, low: `conductivitytk/kpmkubo.py` (The KPM conductivity integrates every random vector even when no error bar is requested)

Status (`linear-optics-2`): confirmed by the verifier; the finder marked it candidate. Area `linear-optics`, line 1294, `optical_conductivity, _dc_bastin (line 1322)`.

With return_error=False, the default, optical_conductivity calls absorptive() on the moments of every random vector and then averages the results. In the same way, dc_conductivity with mode='bastin' calls bastin() on every vector. Both are linear in the moments, so one call on the mean of the moments gives the same mean. The code already does this for reactive_part. Each extra call rebuilds Y (8 nd^2 M^3) and redoes the loop over the frequencies (the thermal weights and the contraction at every frequency). So ntries - 1 such calls are wasted per run. The moments cost about 4 nd(nd+1)/2 N M^2 per vector, so the saving relative to them is of order M/N. It is large for a few thousand orbitals and a few percent at 1e5. The reactive transform is the same in both paths and can dominate at small delta, so the gain on the whole call is modest.

Case: g = geometry.honeycomb_lattice().get_supercell(40), h = g.get_hamiltonian(has_spin=False) (3200 orbitals), h.add_haldane(0.1), random onsite of width 0.3 (seeded), h.shift_fermi(0.4). Call: h.get_optical_conductivity(energies=np.linspace(0.,4.,100), delta=0.03, integration='kpm', ntries=10, seed=3). The default T=delta, the Jackson kernel and reactive=True.

Measured: Call path: conductivity.optical_conductivity -> kpmkubo.optical_conductivity -> the loop over moments(), with absorptive(st,mu,energies) per vector -> Y build and frequency loop per vector. The cost is now ntries*(8 nd^2 M^3 + nw*nj*M*nd^2). After the fix it is one such call. The dc route has the same structure, with bastin per vector. The prototype gives the same tensor at the small size, relative maxdiff 3e-16.

Verifier: The agent read optical_conductivity and _dc_bastin: with return_error=False both still run absorptive() or bastin() on the moments of every random vector and average afterwards, while the reactive part is already done once on the mean. Both transforms are linear in the moments, and the agent checked this on the optical route and on the Bastin route. Not recorded: kpm_optical_conductivity.md only says that the reactive transform is done once on the mean. The gain is modest when the reactive transform dominates, as the finder says. The timing script covers the optical route only; it runs with AUDIT_SMALL=1 through the wrapper (exit 0, relative maxdiff 3e-16) and the agent did not edit it. Same 18-orbital disordered Haldane cell, delta=0.15, npol=30, ntries=3, seed=11. optical_conductivity(energies=np.linspace(0,3,12), reactive=False): 3 calls of absorptive for 3 vectors; with the default reactive=True 4 calls. absorptive on the mean moments against the call: 7.8e-16 on a maximum of 1.179; with the reactive part 7.8e-16 on 1.271. bastin on the mean moments against dc_conductivity at 7 Fermi levels: 4.3e-15 on a maximum of 0.586. The vectors do differ: sigma_xx of two vectors at the middle level is 0.0090 and 0.0105.

Repair proposed: In optical_conductivity, when return_error is False, sum the moments only (musum is already kept) and call absorptive and reactive_part once on musum/len. In dc_conductivity, pass return_error down to _dc_bastin and, when it is False, call bastin once on the mean moments. The per-vector path stays for return_error=True. Verifier's note: For the dc route the mean of the moments has to be accumulated inside _dc_bastin (or return_error passed down to it), since it returns the list of samples today.

Related record: none. kpm_optical_conductivity.md lines 339 and 528 record that the reactive transform is done once on the mean and that it is heavy at small delta, but they say nothing about the absorptive part or bastin being done per vector.

Timing script: `linear-optics_2.py` (checked by the verifier: true).

## 86. optimization, low: `conductivitytk/kubo.py` (The band sum_rule_weight does one n^3 product per Cartesian pair)

Status (`linear-optics-3`): confirmed by the verifier; the finder marked it candidate. Area `linear-optics`, line 735, `sum_rule_weight`.

sum_rule_weight computes the band diagonal <n|d2H/dK_a dK_b|n> for each of the six pairs (a,b) with a batched einsum 'kin,kij,kjn->kn', one n^3 product per pair and k-point. It then only contracts this diagonal with the occupations. The trace sum_n f_n <n|M|n> is Tr[rho M], with rho = U diag(f) U^dagger. This needs one n^3 product per k-point and then n^2 per pair. The diagonalization and the build of the second derivatives stay, so the gain is bounded by six products against one. The routine is a diagnostic of the f-sum rule and is rarely called.

Case: g = geometry.honeycomb_lattice().get_supercell(6), h = g.get_hamiltonian(has_spin=True) (144 orbitals), h.add_rashba(0.2), h.add_exchange([0.1,0.2,0.3]), random onsite of width 0.3 (seeded), h.shift_fermi(0.3). Call: conductivity.sum_rule_weight(h, nk=12).

Measured: Call path: conductivity.sum_rule_weight -> kubo.sum_rule_weight -> for each batch of 64 k-points, six einsums 'kin,kij,kjn->kn' over (nk,n,n) arrays. The cost per k-point is now eigh + 6 n^3. After the fix it is eigh + n^3 + 6 n^2. The prototype gives the same W at the small size, maxdiff 2e-16.

Verifier: The agent read kubo.sum_rule_weight: six einsums 'kin,kij,kjn->kn' per batch, one n^3 product per Cartesian pair and k-point, and the result is only contracted with the occupations. Tr[rho M] with rho = U f U^dagger gives the same number from one n^3 product per k-point. The gain is bounded (the diagonalization and the second derivatives stay) and the routine is a diagnostic, so opt-low is right. Not recorded: item 76 of bug_audit_9.md is a different change. The timing script runs with AUDIT_SMALL=1 through the wrapper (exit 0, maxdiff 2e-16 on W=0.61) and the agent did not edit it. Spinful honeycomb 2x2 supercell (16 orbitals), add_rashba(0.2), add_exchange([0.1,0.2,0.3]), seeded random onsite of width 0.3, shift_fermi(0.3), nk=5, T=0.05 (the default). Package: W_xx=0.61058361, W_xy=5.5481e-4, W_yy=0.61134302. An explicit loop over the bands with numpy eigh per k-point, sum_n f_n <n|d2H|n>, differs by 2.0e-18; Tr[rho M] per k-point differs by 7.5e-18. The z components are exactly zero in all three.

Repair proposed: Per batch, build rho = (wb*f[:,None,:]) @ conj(wb).transpose(0,2,1). Then accumulate W[a,b] += Re sum_kij rho[k,j,i] d2[a][b][k,i,j], with np.einsum('kji,kij->',rho,d2[a][b]) or a vdot over the flattened arrays.

Related record: none. bug_audit_9.md item 76 dropped a different change, skipping the z axis in _bands_and_velocities.

Timing script: `linear-optics_3.py` (checked by the verifier: true).

## 87. optimization, low: `conductivitytk/shg.py` (Spin-degenerate Hamiltonians run all 2n bands where one spin block times 2 is exact)

Status (`nonlinear-optics-2`): confirmed by the verifier; the finder marked it candidate. Area `nonlinear-optics`, line 319, `_sigma2_grid; also shgsimplex.sigma_triangle, nonlinearkernel._nonlinear_sum, photocurrent.injection_current, nonlineardc._channel_tensors and _order3`.

get_hamiltonian() is spinful by default. With no magnetism and no spin-orbit coupling, every hopping is an orbital matrix times the spin identity. Every charge response of this area is then exactly twice that of one spin block. Measured: 2 times the spinless result to 2e-15 for the grid SHG, the injection rate, the rectified total and the dc terms at second and third order, and to 8e-13 for the triangle SHG. The routines still run all 2n bands. The O(n^3) parts per k-point cost 8 times what one block costs: the diagonalization, the vertex rotations and the velocity-gauge commutators at every frequency. In the triangle integration, the spinful gapped honeycomb lattice has 97 catalogue terms (65 after _prune) against 9 for one block, and the source kernel works per simplex and per term. This is a symmetry gate, and the package already has it. chitk.localspinchi.is_spin_degenerate is used by kondotk/cotunneling.py and the spinon spectra since bug_audit_7, where one spin block took the cotunneling spectrum from 3.12 s to 0.57 s.

Case: geometry.honeycomb_lattice().get_hamiltonian() (spinful by default), add_sublattice_imbalance(0.5), get_supercell(2) (16 bands): shg_conductivity(energies=50 points on [0.1,3], nk=48, delta=0.05, components=None). The same model with add_haldane(0.05), strain.uniaxial_strain(d=[1,0.4,0],s=0.15) and shift_fermi(-0.9): injection_current(nk=60, delta=0.05) on get_supercell(2), and nonlinear_dc_conductivity(nk=40)['total'] on get_supercell(3) (36 bands). The prototype is hs = h.copy(); hs.remove_spin(channel='up'); then 2*f(hs).

Measured: The call path is every public routine of the area, through its mesh loop, once per call. The cost goes from O(nk^d (2n)^3) per frequency to O(nk^d n^3), a factor 8 on the cubic parts. In the triangle terms the factor is 7 to 11 (65 or 97 terms against 9). The two paths differ by at most 2.4e-14 relative (AUDIT_SMALL run). The triangle case is left out of the timing script, because its first call compiles for about 100 s. No timing was taken on this machine.

Oracle: The full spinful calculation through the same routine. Separately, spinful against twice spinless on a strained Haldane metal for every routine, the triangle included.

Verifier: The agent checked that a spinful Hamiltonian with no magnetism and no spin-orbit coupling gives exactly twice the response of a spinless build of the same model, for the grid SHG, the injection current and the nonlinear dc total. The up block of remove_spin is the spinless build, and is_spin_degenerate is False as soon as Rashba or an exchange field is added. The routines run all 2n bands today. The agent did not run the triangle case (the finder's 8e-13 and the 65 against 9 terms); 65 of 97 is what the occupations give for 4 bands. Recorded only in part: qtci_shg.md names the merge of equal pairs in the source kernel, and bug_audit_7.md did the spin block for the local spin response; a gate at the entry of the optics routines is not recorded. The timing script runs with AUDIT_SMALL=1 through the wrapper (exit 0, relative maxdiff 2.4e-14) and the agent did not edit it. Spinful against twice a has_spin=False build, same terms. Gapped honeycomb (sublattice imbalance 0.5), shg_conductivity at 9 frequencies on [0.2,3], nk=10, delta=0.05, all components: 5.0e-15 on a maximum of 0.551. Strained Haldane metal 2x2 supercell (16 against 8 bands): SHG grid at nk=6, 6.5e-15 on 0.367; injection_current at nk=6, 2.4e-15 on 0.096; nonlinear_dc_conductivity(nk=8)['total'], 2.8e-15 on 0.220. Hoppings of the up block of remove_spin against the spinless build: maximum difference 0, same lattice vectors. is_spin_degenerate: True for both models, False with add_rashba(0.2) and with add_exchange([0,0,0.3]). gauge='length' at T=0 on the spinful gapped cell raises ValueError (needs a nondegenerate spectrum); on the spinless build it runs.

Repair proposed: Add one helper at the entry of shg._sigma2_grid, shgsimplex.sigma_triangle and sigma_qtci, nonlinearkernel._nonlinear_sum, photocurrent.injection_current, and nonlineardc._channel_tensors (charge channel) and _order3. If h.has_spin and not h.has_eh and is_spin_degenerate(h), run on the up block and multiply the result by 2. The spin channel of such a state is zero, and the up and dn channels are the block itself. Verifier's note: The gate changes one behaviour: gauge='length' refuses the spin-degenerate spinful cell today and would return a number on the spin block. This is the right number, but it turns a refusal into a result, so it is the maintainer's choice whether the gate goes in at _sigma2_grid or only in the velocity-gauge routines. The agent found no test that pins this refusal on a spin-degenerate cell. The gate has to exclude Nambu Hamiltonians and leave the spin channels of nonlineardc to _spin_channels, as the finder writes.

Related record: Partly. qtci_shg.md, 'What is left open', names merging the equal pairs of the source kernel, spin copies among them. A spin block at the entry of every routine of the area is not recorded.

Timing script: `nonlinear-optics_2.py` (checked by the verifier: true).

## 88. optimization, low: `bsetk/pairbasis.py` (The step occupations of the loop are rebuilt at every Q of the thermal Hall, Chern and exciton maps)

Status (`bse-4`): confirmed by the verifier; the finder marked it candidate. Area `bse`, line 66, `PairBasis.__init__ (step_occupations)`.

PairBasis(occupations="loop") calls step_occupations(h), which runs temperaturetk.occupations.loop_occupations: a copy of h, its dense form and an eigenvalue solve of the whole mesh of the loop (h.filling_nk). magnon_bands_tdhf builds it once and passes it to every q-point. thermalhall._magnon_branch (magnon_fluxes and magnon_thermal_hall, nq^2 = 576 points at the default nq=24), topology._magnon_modes and _exciton_modes (mode_chern, 144 points at the default), bands.exciton_bands (nq points) and spectral._qpath_map (twice per q-point when energies=None) rebuild it at every point. The cost exists only when h.filling is set, that is for a mean field converged at a filling, and it is small against the Casida solve of a large pair basis, so it matters for small pair bases on many Q points, the thermal Hall and Chern regime.

Case: Saturated honeycomb ferromagnet of tests/magnon/test_magnon_thermal_hall.py: bonds t = 1, 0.9, 0.8, t' = 0.3, add_kane_mele(0.15), add_zeeman([0,0,3]), get_mean_field_hamiltonian(U=8, filling=0.5, mf="ferro", nk=6, tol=1e-10); thermalhall.magnon_fluxes(h, nq=16, shift=(0.03,0.07), nk=6) against the same call with occupations=step_occupations(h).

Measured: Call path: magnon_fluxes -> _magnon_branch -> magnon_matrix -> magnon_problems -> PairBasis -> step_occupations -> loop_occupations -> filling.eigenvalues, once per Q. Per Q now: one copy of h and one eigenvalue solve of nk_loop^d matrices of size norb; after: once for the whole mesh. Fluxes and energies identical (maxdiff 0) at the small size; no timing taken here. The prototype covers the magnon routes only, through the occupations= keyword that magnon_fluxes forwards; BSE with solver="dense" refuses unknown keywords and _qpath_map filters on _keys, so the exciton routes need a new pass-through.

Oracle: The current per-Q call.

Verifier: The agent read PairBasis, step_occupations and loop_occupations, and counted the calls. PairBasis(occupations='loop') calls step_occupations, which diagonalizes the mesh of the loop (eigenvalues only) whenever h carries a filling, also when it then returns None because no level is partly filled. magnon_bands_tdhf builds it once; exciton_bands and magnon_fluxes build it at every Q. The agent confirmed mode_chern and spectral._qpath_map by reading only (they do not pass occupations). The cost per Q is one eigenvalue solve of the loop mesh next to the two solves with eigenvectors of the pair basis and the Casida problem, so opt-low is right. sparse_kpm_mean_field.md records only that magnon_bands_tdhf builds the occupations once for every q; the other routes are not recorded as left on purpose. The timing script runs with AUDIT_SMALL=1 through the wrapper (exit 0, maxdiff 0) and the agent did not edit it. Counters on pairbasis.step_occupations and filling.eigenvalues. Neel honeycomb (U=3, filling=0.5, nk=4; filling_nk=4, step_occupations returns None): magnon_bands_tdhf on 4 q-points, 1 call and 1 mesh diagonalization; exciton_bands on 4 q-points, 4 and 4. Saturated honeycomb ferromagnet (Kane-Mele 0.1, Zeeman 3, U=8, filling=0.5, nk=4): thermalhall.magnon_fluxes(nq=4, shift=(0.03,0.07), nk=4), 16 calls and 16 mesh diagonalizations for 16 Q points; with occupations=step_occupations(h) passed, 0 and 0, and the same result: fluxes and energies differ by exactly 0 (largest flux 3.1414, energies from 4.586 to 5.951).

Repair proposed: Build step_occupations(h) once in magnon_fluxes, mode_chern (magnon and exciton), exciton_bands and spectral._qpath_map, and pass it down; add an occupations= keyword to BSE and to the spectral solvers so the exciton routes can receive it. Verifier's note: The timing script covers magnon_fluxes only. The exciton routes need a new occupations= pass-through in BSE and in the spectral solvers, as the finder says, and have no prototype.

Related record: none; magnon_bands_tdhf already hoists it (commit 5903608e)

Timing script: `bse_4.py` (checked by the verifier: true).

## 89. optimization, low: `chitk/pairchi.py` (pair_chi0 visits every k-point in Python and calls bloch_phase once per pair)

Status (`chi-5`): confirmed by the verifier; the finder marked it candidate. Area `chi`, line 363, `pair_chi0`.

The CPU branch of pair_chi0 takes the bands batch by batch from gridchi.mesh_bands, and then loops over the k-points of each batch in Python: per k-point it calls geometry.bloch_phase once for every pair of the basis, recomputes the occupations, the band-pair factors and np.nonzero, and gathers M[(n,m),P] for that k-point alone. All of it can be done per batch: the phases are one exponential of the (k, pair) matrix 2 pi (k+q).R_P, the factors are pair_factors broadcast over the batch, and M is one gather over the kept (k,n,m). The products of _accumulate do not change, so the gain is for a small cell on a fine mesh, where this overhead is a large part of the cost; bug_audit_9 item 9 rewrote the accumulation and measured it slower than before on tiny bases (0.75x on a 12-pair chain), which is this per-k-point work. The same Python loop over the mesh runs in spin_flip_sectors at every q of magnon_bands_pair, although the sectors do not depend on q, and could be computed once per path.

Case: geometry.honeycomb_lattice().get_hamiltonian(has_spin=True); add_onsite([0.1,-0.1]); add_exchange([0.,0.1,0.4]); add_rashba(0.1); W = bsetk.interaction.density_interaction(h, U=3., V1=0.5); pairs from pairchi.spinorbital_pairs and _complete_spin_blocks (32 pairs); pairchi.pair_chi0(h, pairs, q=[0.1,0.05,0.], energies=np.linspace(-2,2,100), delta=1e-2, nk=30, T=0.05).

Measured: Call path: get_magnon_bands (method 'rpa' or 'pair' with an interaction between sites) -> magnon_bands_pair -> pair_rpa_poles at every q -> pair_chi0; also get_spinchi_full and get_spinchi_ladder on the pair route, once per q of the mesh for the local response. Hit nk^dim times per q. Now: nk^dim * npair Python calls of bloch_phase plus about ten small numpy calls per k-point, per q. After: a few numpy calls per batch of k-points. The prototype gives the same array (maxdiff 0 at the small size).

Oracle: the current pair_chi0 on the same inputs

Verifier: The call path is real: pair_rpa_poles and the pair route of the spin response call pair_chi0 once per q, and its CPU branch loops over the k-points of each batch in Python with one bloch_phase call per pair. The prototype is a different code path that gives the same array; a shifted q changes it by 0.1, so the comparison is not the same route twice. spin_flip_sectors does run at every q, through _channel_pairs, only for a state and interaction that conserve Sz and a channel other than 'all'. Inputs of the finding at the small size (32 pairs, nk=4, 10 energies): maxdiff 0, both routes making one _accumulate call. With pairchi._chunk_size patched to 300, so that both make many calls: nk=9, T=0.05, 7 energies, max|a|=0.828, max|a-b|=5.3e-16; nk=7, T=0.3: 3.9e-16. Prototype at q+[1e-3,0,0]: 0.103 away, so the test can see a difference. The script runs with AUDIT_SMALL=1 through the wrapper, exit 0.

Repair proposed: Replace the inner loop over c in pair_chi0 by the batched form of the timing script: phase = exp(2j*pi*((ks[i0:i0+b]+q)[:,:dim] @ R.T)), the factors of pair_factors broadcast over the batch, kk,ns,ms = np.nonzero(fac!=0), M = conj(U1[kk,iP,ns])*U2[kk,jP,ms]*phase[kk] in chunks of _chunk_size, then _accumulate. Hoist spin_flip_sectors out of the q loop of magnon_bands_pair. Verifier's note: The prototype leaves out two things that pair_chi0 has and the repair must keep: the levels of the mean-field loop (ref.energies(E,T) on E1 and E2 before the factors) and eigen passed to mesh_bands. The agent edited chi_5.py in place: a warm-up of both routes on a 2x2 mesh before the clock, since the first call loaded the numba kernels of the batched diagonalization inside the time of the current route only.

Related record: none (bug_audit_9 item 9 is the earlier rewrite of _accumulate)

Timing script: `chi_5.py` (checked by the verifier: true).

## 90. optimization, low: `chi.py` (elementchi_row recomputes the Lindhard denominators once per output orbital)

Status (`chi-6`): confirmed by the verifier; the finder marked it candidate. Area `chi`, line 64, `elementchi_row (chargechi_row, chargechi_reciprocal)`.

elementchi_row loops over the output orbital jj in prange and, for each, over all pairs of states (i,j), computing the occupations and the denominators 1/(e_i-e_j-w+i delta) again and allocating a new array of length len(es) in the innermost loop. The denominators do not depend on jj, so they are computed n times. With u[i,jj] = conj(W[i,ii]) W[i,jj] and v[j,jj] = W[j,ii] conj(W[j,jj]) the row is out[jj,w] = sum_i u[i,jj] (F_w @ v)[i,jj], with F_w[i,j] = (o_i-o_j)/(e_i-e_j-w+i delta) built once, so the work becomes one batched matrix product per block of frequencies in BLAS. chargechi_reciprocal calls chargechi_row once per orbital of the site, each with its own diagonalization, and timeevolution.evolve_chi uses it. It is a 0D legacy route, hence low.

Case: Open spinful chain of 120 sites as a 0D island: g = geometry.chain().get_supercell(120); g.dimensionality = 0; h = g.get_hamiltonian(has_spin=True); h.add_onsite(lambda r: 0.3*np.sin(3.1*r[0])); h.add_exchange([0.1,0.2,0.3]); chi.chargechi_row(h, i=3, es=np.linspace(-3,3,200), delta=1e-2, temp=1e-2).

Measured: Call path: chi.chargechi_reciprocal (norb calls) and timeevolution.evolve_chi -> chargechi_row -> elementchi_row, once per row. Now: n^3*ne complex divisions and n^3 temporary arrays of length ne. After: n^2*ne divisions and an n^3*ne batched matrix product. The prototype agrees to 9.5e-16 at the small size.

Oracle: the current chargechi_row on the same inputs

Verifier: elementchi_row recomputes the occupations and the n^2 denominators inside the prange over the output orbital and allocates an array of len(es) in the innermost loop. chargechi_row is called by chargechi_reciprocal, once per orbital of the site, and by timeevolution.evolve_chi, and by nothing else, so this is a 0D legacy route and opt-low is the right level. The prototype is the same contraction with F built once and agrees to rounding. Script at the small size (open spinful chain of 8 sites as a 0D island, 16 orbitals, 20 energies, delta=temp=1e-2, i=3): max|chi|=1.089, maxdiff 9.5e-16. Runs with AUDIT_SMALL=1 through the wrapper, exit 0, with the kernel compiled before the clock.

Repair proposed: Build F once per block of frequencies and contract with u and v as in the timing script; in chargechi_reciprocal diagonalize once and take the rows of all orbitals of site i from the same eigenpairs.

Timing script: `chi_6.py` (checked by the verifier: true).

## 91. optimization, low: `topology.py` (get_berry_curvature_path rebuilds the Bloch generator and diagonalizes four corners serially at each of its 600 k-points)

Status (`topology-8`): confirmed by the verifier; the finder marked it candidate. Area `topology`, line 54, `get_berry_curvature_path`.

In the default Wilson mode get_berry_curvature_path calls topology.berry_curvature once per k-point. Each call goes through occ_states_generator, which calls h.get_hk_gen() again, and then builds and diagonalizes the four plaquette corners one at a time. mesh_chern and get_berry_curvature_master already route the same Wilson curvature through the batched kernel topologytk.berry.berry_curvature_mesh, which takes any list of k-points.

Case: geometry.honeycomb_lattice().get_hamiltonian(has_spin=True), add_haldane(0.1), add_exchange([0,0,0.2]), h.get_supercell(3) (36 orbitals, sparse); topology.get_berry_curvature_path(h,nk=600,write=False).

Measured: Call path: h.get_berry_curvature_path() (nk=600 by default) -> per k berry_curvature -> occ_states_generator -> h.get_hk_gen(), then 4 Bloch builds and algebra.eigh: 600 generator builds and 2400 serial diagonalizations. After: one batched numba-parallel diagonalization of the 2400 corners. The curvature agrees to 5.9e-14 relative on a sparse 2x2 supercell.

Verifier: In the Wilson mode get_berry_curvature_path calls topology.berry_curvature once per k-point, serially when parallel.cores is 1, and each call rebuilds the generator and diagonalizes four corners. berry_curvature_mesh, which mesh_chern already uses, takes the list of k-points of the path and gives the same curvature. Script at the small size (spinful honeycomb, add_haldane(0.1), add_exchange([0,0,0.2]), 2x2 supercell, 16 orbitals, sparse, 40 k-points of the default path, dk=0.01): largest relative difference 5.9e-14. Runs with AUDIT_SMALL=1 through the wrapper, exit 0.

Repair proposed: In get_berry_curvature_path, when use_berry_curvature_mesh(h,mode=mode,window=window,max_waves=max_waves) is true (no window, no max_waves, no os_gen, mode Wilson), convert the k-points with get_k2K_generator if reciprocal=True and call berry_curvature_mesh(h,kpath,dk=dk) once, as mesh_chern does. Otherwise keep the per-k route. Verifier's note: The batched call is valid for the cases use_berry_curvature_mesh accepts; window, max_waves, an operator and the Green mode keep the per-k route, and reciprocal=True needs the conversion of the k-points first, as the finding says.

Related record: none. bug_audit_9.md #35 batched mesh_chern and get_berry_curvature_master, not the path.

Timing script: `topology_3.py` (checked by the verifier: true).

## 92. optimization, low: `ldos.py` (dos_site_kpm runs one serial recursion per k-point and orbital)

Status (`kpm-dos-ldos-4`): confirmed by the verifier; the finder marked it candidate. Area `kpm-dos-ldos`, line 76, `dos_site_kpm`.

ldos.dos_site(mode="KPM") calls kpm.moments_local_dos once per k-point and per orbital of the site. Each call is a serial numba recursion (python_kpm_moments_complex/real, no prange). The block recursion pairmomentsnumba.pair_values, with the site's diagonal pairs, runs every k-point in one call, one k-point per thread, and contracts the moments with kpm_ldos_basis at the requested energies. Both use the doubling, so the gain is at most the number of threads. The same change removes the interpolation error of kpm-dos-ldos-8.

Case: examples/2d/ldos_vacancy: g = geometry.honeycomb_lattice().supercell(30); g = g.remove(g.closest_index([0,0,0])); h = g.get_hamiltonian(has_spin=False); ldos.dos_site(h, nk=5, mode="KPM", i=g.closest_index([0,0,0]), energies=np.linspace(-1,1,500), delta=0.01, scale=10).

Measured: Call path: dos_site -> dos_site_kpm -> nk^d*(orbitals of the site) serial recursions of 2*npol moments (25 at nk=5 in 2D, npol=1850), each O(npol*nnz) on one thread. After: one call with the same total work spread over the threads. Under AUDIT_SMALL the printed maxdiff 4.6e-3 is entirely the interpolation of the current path: current against exact 7.3e-3 of the maximum, proposed against exact 5e-15.

Verifier: dos_site_kpm calls kpm.moments_local_dos once per k-point and per orbital of the site, a serial recursion. pair_values runs the k-points in one call and contracts at the energies asked for. The gain is bounded by the thread count, so opt-low is right. The change also removes the interpolation of kpm-dos-ldos-8. Timing script at the small size (4x4 honeycomb supercell with a vacancy, 31 sites, nk=2, delta=0.1): current against the exact Jackson profile 7.3e-3 of the maximum, proposed against exact 5.4e-15. The printed maxdiff 4.6e-3 is the interpolation of the current path.

Repair proposed: Build ms = [H(k)/scale] with sparse_hk_gen and call densitymatrix_kpm._pair_values_of(h, None)(ms, pairs_of_site_i, kpm_ldos_basis(energies, scale, 2*npol)). Sum over the pairs, average over k, and run check_scale on the returned largest moment. Verifier's note: Do it together with kpm-dos-ldos-8.

Related record: bug_audit_9.md #31 (the profile moved out of the loop, closed); the serial per-k recursion is not recorded

Timing script: `kpm-dos-ldos_4.py` (checked by the verifier: true).

## 93. optimization, low: `spectrum.py` (get_filling of a Nambu Hamiltonian multiplies every eigenvector by a dense electron projector in a Python loop)

Status (`operators-spectra-9`): confirmed by the verifier; the finder marked it candidate. Area `operators-spectra`, line 597, `get_filling_spinful_nambu`.

get_filling_spinful_nambu densifies the electron projector, which is diagonal. Then it loops over every eigenstate of the mesh and computes conj(w).dot(pe@w). The electron weight of all the states is one product, (|W|^2)@diag(pe). The gain is a constant factor on the smaller part of the call, since get_eigenvectors in the same call also costs O(nk^d N^3).

Case: geometry.honeycomb_lattice().get_supercell(6) (72 sites, 288 Nambu orbitals), has_spin=True, add_onsite(0.3), add_swave(0.1); h.get_filling(nk=6)

Measured: Call path: h.get_filling() on a spinful Nambu h -> get_filling_spinful_nambu. Now it builds an N x N dense projector and runs nk^d N Python iterations of O(N^2) each, O(nk^d N^3) in total. Proposed: O(nk^d N^2) with no loop. The prototype agrees within 1e-16 at the small size.

Verifier: get_filling_spinful_nambu makes the diagonal electron projector dense and loops over every eigenstate with conj(w).dot(pe@w). One product gives the electron weight of all states. The gain is a constant factor next to the diagonalization, so opt-low is right. Timing script at the small size (honeycomb cell, spinful, onsite 0.3, s-wave 0.1, nk=4): 0.4989453158135054 against 0.4989453158135053. The agent's own case, spinful square with onsite 0.5 and s-wave 0.1: code 0.3627498126200107, vectorized 0.3627498126200109, BCS formula on the same mesh 0.3627498126200109.

Repair proposed: pe = operators.get_electron(h).diagonal().real; ne = np.sum(occ*((np.abs(ws)**2)@pe)). Divide by the number of kpoints, len(es)//N, which also repairs operators-spectra-4. Verifier's note: Do it together with operators-spectra-4.

Timing script: `operators-spectra_9.py` (checked by the verifier: true).

## 94. optimization, low: `symmetrytk/pointgroup.py` (_match_geometry pairs the sites by an O(N^2) Python double loop for every candidate operation)

Status (`operators-spectra-10`): confirmed by the verifier; the finder marked it candidate. Area `operators-spectra`, line 268, `_match_geometry`.

For every candidate operation that maps the lattice onto itself, _match_geometry compares each transformed site with every site of the geometry, in a Python loop with a few numpy calls per pair. find_point_group runs it for every candidate of every axis and center. close_group runs it again through compile_symmetry for every group element. A KD-tree on the fractional coordinates, periodic along the lattice vectors, finds each partner in O(log N). This matters for a supercell or a moire cell of hundreds of sites. For a primitive cell of a few sites the loop is negligible.

Case: geometry.honeycomb_lattice().get_supercell(10) (200 sites); pointgroup.find_point_group(g)

Measured: Call path: wanniertk.wannierize (point-group enforcement) -> pointgroup.find_point_group and close_group -> _match_geometry, directly and through compile_symmetry. Now O(N^2) Python iterations per candidate, about half of that for an operation that is a symmetry. Proposed: O(N log N) in compiled code. On a 2x2 honeycomb supercell the prototype finds the same 19 operations with the same site permutations.

Verifier: _match_geometry compares every transformed site with every site in a Python double loop, for every candidate of find_point_group and again in compile_symmetry. The callers are in the Wannierization only, so it matters for large cells and opt-low is right. Timing script at the small size (2x2 honeycomb supercell, 8 sites): 19 operations from both routines with the same permutations. The agent's own cases with non-periodic directions: zigzag ribbon of width 2 (3 operations), armchair ribbon of width 3 (3 operations) and the AB bilayer (9 operations) give the same names and zero permutation mismatches with the prototype.

Repair proposed: Build one cKDTree of the stored fractional coordinates, wrapped into [0,1) with boxsize 1 along the periodic directions. Query the transformed sites with radius max(tol_frac,tol_pos). Then check the per-component tolerances and the uniqueness of the permutation as now. Verifier's note: The loop takes the first site within the tolerance and the tree the nearest one. They differ only when two sites are closer than the tolerance.

Timing script: `operators-spectra_10.py` (checked by the verifier: true).

## 95. optimization, low: `aaatk/aaa.py` (Each greedy step of aaa forms the left factor of an SVD that is never read)

Status (`backends-6`): confirmed by the verifier; the finder marked it candidate. Area `backends`, line 80, `aaa`.

Every greedy step takes np.linalg.svd(A[J,:], full_matrices=False) of the (M-m) x m Loewner matrix and uses only the last right singular vector. The economy SVD still forms the (M-m) x m left factor U. The R factor of a QR (mode="r", no Q formed) has the same right singular vectors, and its SVD is m x m. LAPACK already does the QR first for a tall matrix, so the gain is the unused U, a constant factor, not a change of scaling.

Case: Timing: a sum of 70 poles near the real axis sampled on M=2000 points of [-1.2,1.2], aaa(F, Z, tol=1e-13, mmax=100) against the same greedy loop with the weights from np.linalg.svd(np.linalg.qr(A[J,:], mode="r")).

Measured: Call path SelfenergyAAA.__init__ -> aaa for every nonzero entry of the dim x dim self-energy, in every refinement round (up to maxrounds=20), per lead, in every dc_current with the default selfenergy_method="aaa". Per step now an economy SVD with U, O(M m^2) with the larger constant; after, a QR without Q plus O(m^3). The candidate grid was 594 to 1701 points in the cases the agent ran and can reach ncand_max=20000. The small check gives the same support points and the same interpolant (maxdiff 0).

Oracle: the interpolant r(z) of the current aaa on a dense test grid

Verifier: Each greedy step of aaa takes an economy SVD of A[J,:] and uses only Vh[-1]. The SVD of the R factor of a QR has the same right singular vectors, since A^H A = R^H R. The gain is a constant factor (the unused U), and the finder says so. AUDIT_SMALL=1: 10 poles, M=400 points, mmax=30. Both versions pick 11 support points, the true error is 2.4446e-12 for both, and the interpolants agree with relative maxdiff = 0.000e+00 on 20001 points. No timing taken here.

Repair proposed: R = np.linalg.qr(A[J,:], mode="r"); _,_,Vh = np.linalg.svd(R); w = Vh[-1,:].conj(). Compare r(z), not w, in a test, since the phase of w is free.

Related record: aaatk/selfenergy_aaa.py's header records the earlier full_matrices=True fix; the left factor that remains is not recorded

Timing script: `backends_6.py` (checked by the verifier: true).

## Repairs, 13 December 2026

The 25 confirmed wrong numbers were repaired the same day, on the branch `audit12-fixes`, one
commit per finding. Each repair was written by one agent in its own worktree, test first (the
new test failed on the unrepaired code), and read by a second agent that rebuilt the case on the
repaired code with its own oracle. Every review approved, the one of `scf-core-1` and
`scf-core-2` after a change to two docstrings, which was not reviewed again. The four items the
geometry and leaves repairs left open were then fixed on the same branch (8f0ab19d, 1ae0c1b8,
ed44e14b). The crashes, the silent misuses, the minor items and the optimizations are not
repaired. The whole suite on the branch, run on a cluster node at 4 threads with `--run-slow`, gave 1364 passed and 18 failed in 23 minutes, against 1286 passed and 19 failed on 04574753. The 18 failures are the same on both trees and come from the staging, which copied `src`, `tests` and `pyproject.toml` only, so the tests of the examples and of the guide found neither; `tests/documentation` passes on the branch locally. The nineteenth failure of the baseline, `test_half_block_gives_the_spectra_of_the_full_matrix`, missed its bound of 1e-12 by 1.5e-14 on an AMD node and passed on the Intel node of the second run, so that bound sits at the rounding of the machine.

What each repair measured after the change:

- `topology-1`, fixed in 366c10b6. B(k,e) is built from G at k alone, with dG = G dH G, in the dense and the sparse branch. No Green's function is differenced, and the step no longer scales with delta. The sign is decided by the Chern test. After the repair, on Haldane t2=0.1: (a) the mean of the occupied operator on 24x24 at delta=0.02 is +0.99979 against get_chern +1.00000, and with a1 and a2 exchanged it is -0.99979 against -1.00000. (b) At K with the default delta=0.1 it is +13.272 on the occupied band. At delta=0.01 it is 13.434, against the Wilson value 13.436. The difference at delta=0.1 is the broadening factor gap^2/(gap^2+delta^2) = 0.988. (c) At k=(0.31,0.17) it gives 0.005240 at delta=0.1, 0.0052495 at delta=0.02 and 0.0052498 at delta=0.01, against Wilson/2pi 0.0052500. The dense and the sparse branch agree to 1e-9. szberry on Kane-Mele 0.1 at (0.3,0.3) gives [4.467,4.467,-4.467,-4.467], the opposite sign of the old dense values.
- `topology-2`, fixed in 1fff91a4. integral=False now returns minus Re of the raw integrand. On the case of the finding (Haldane 0.1, mass 0.05, k=(0.3,0.3), delta=0.05), the sum is -1081.168 against dOmega_dE -1081.178 at e=-0.6, and +1948.346 against +1948.318 at e=-0.5. On the buckling supercell with the valley operator, the sum equals dOmega/dE to 2e-7 relative.
- `topology-3`, fixed in 68a71c14. The spacing of each direction is taken from the distinct reduced coordinates. A kmesh that is not an evenly spaced product grid is refused with a ValueError, and a dk of the caller is kept. On Haldane 0.15 with mass 0.1: kmesh 12x8 gives 1.0000000, 16x6 gives 1.0000000 and 12x12 gives 1.0000000, against nk=[n1,n2] 1.0. The Green mode gives 1.0016808 with the 12x8 kmesh and with nk=[12,8], a ratio of 1. A shuffled 12x8 kmesh also gives 1.0. The density of partial_kmesh(2,nk=20,f=0.5) is unchanged at 6.25e-4.
- `chi-1`, fixed in 37326c2c. On a Nambu Hamiltonian chiAB_q takes A=B=tau_z for A=B=None and halves every response. Case at nk=400, delta=1e-9, T=0.02: get_chi at q=0 is -0.3317826327346945, where it was -1.979e-6; the oracle dn/dV is -0.33178263273469. At q=0.17 it is -0.3688755551368072, where it was -0.59101; the BCS value is -0.36887555513681. Modes matrix, trace and diagonal give the same number. integration='triangle' gives -0.368863. Normal state with the Nambu doubling: when q is on the mesh, it equals the plain chain to 5e-16 at w=0 and w=+-0.3, for the charge and for A=B='sz'. At q=0.17 with nk=40 the two differ by 4e-4, because the hole sector samples k-q off the mesh; at nk=400 the difference is 4e-16. Mermin on the superconductor now raises ValueError. On the normal Nambu chain Mermin agrees with the plain chain to 3e-5, the same mesh effect. The dressed charge response of a superconductor is conserving since 415e4218, see "Left open by the repairs".
- `chi-2`, fixed in e31aec0c. The spin operators act on the whole Nambu space, and the 1/2 of chiAB_q applies to the bare response before the RPA dressing. Case at nk=400, delta=1e-9: at T=0.1, q=0, xx=yy=zz = -0.018467958803, where it was -0.050737; the Yosida value is -0.01846795880342. At T=0.005, q=0, the response is -3.2e-35, where it was -0.041473; the oracle is about 0. At T=0.1, q=0.17, zz = -0.07468993495, where it was -0.083499; the BCS value is -0.07468992. Dressing check that separates the repair from the old code: the same chain with U=0.8, the mean field at T=0.1, nk=200. The dressed zz is -0.0379782862 and the finite difference of the self-consistent magnetization is -0.0379782903 (relative 1e-7). The bare zz is -0.0358027. The projected operators gave -0.030521 at nk=300. Second check: a Goldstone residual ||M v|| on a ferromagnetic chain with the Nambu doubling (U=6, filling 0.3, no pairing) is 4.62e-6 with and without Nambu. The dressed responses at q=0.2 agree to 6e-17. This check does not separate the repair from the old code, because the old projection is also exact in the normal state. Since 415e4218 the dressed spin response of a Nambu Hamiltonian is dressed together with the charge and the pairing, see "Left open by the repairs".
- `core-hamiltonian-1`, fixed in 7cef46e5. The repetition supercell keeps every hopping: ncut=None means no cut, a block is dropped only when it has no entry at all, and the ncut=3 of films.py is gone. On the audit case (square lattice, exp(-r) hopping, [2,1] supercell, K=(0.13,0.29)) the gap to the folded unit-cell bands goes from 0.0603 to 3.6e-16.
- `core-hamiltonian-2`, fixed in 640b0cc3. V and Vchannels are scattered like the hoppings in both builders. The supercell V equals key by key (difference 0.0) the V of the mean field run on the supercell itself, for U+J1 on the chain (V and all four channels) and for a Nambu swave state on honeycomb (block 16 next to a 32x32 Hamiltonian). Magnons of the Neel chain with U=1 and J1=1: before, a crash with a shape error; after, equal to the folded unit-cell magnons at Q=0 and Q=1/2 to 1.2e-10 (repetition) and 1.0e-10 (matrix). The Goldstone mode at 1e-10 is the largest difference. Excitons of the same chain agree exactly. On the audit's honeycomb case the lowest excitons are 0.401273, 0.401273, 1.402098 for both builders, equal to the unit cell. The 1.328 before the repair is the audit's measurement; The author did not rerun it. The other basis changes are also handled: ribbon, film and finite cluster cut V, remove_sites crops it, and remove_spin and spinless-to-spinful drop it.
- `scf-core-1`, fixed in 4b576c06 and 997a0d61. The double counting is now -<MF>/2 of the mean field after the flags, in the ED tail and the KPM tail. On the 6-site chain at a fixed mu=0.05, U=2 and V1=0.8 with compute_dd=False: before, -15.310 in ED and in KPM. After, -8.2334882 in both, 6e-12 apart, and the Hellmann-Feynman slope matches <dH0/dlam> within 1e-6 (it was 0.0764 off). The pairing-only dimer at U=-3 (compute_normal=False) now gives -2.1666667 = -|U|/2 - 2/|U|; before it was -0.6667. In the audit's case at filling 0.5, compute_dd=False went from -15.0103 to -7.9334882, the hand functional. For the full decoupling nothing moves beyond 1e-11.
- `scf-core-2`, fixed in 4b576c06 and 997a0d61. The double counting now uses the mean field after the constraints, also in spinspin._run_anisotropic_scf. no_magnetism with a field of 0.5 in h0, U=2, filling 0.5: before, -3.5451275 in Vinteraction and in VJinteraction. After, -3.9732493 in both, equal to <H0> + U sum_i (n_i/2)^2 from the eigenvectors within 1e-8. no_SC with a pairing of 0.3 in h0, U=-1, fermi=-0.6: the slope in the onsite scale was 0.0020 against 0.0095, and now matches within 1e-6 in both engines. One case was left open, no_net_moment with a U that changes from site to site; it is fixed in 0dbaf9ff, see "Left open by the repairs".
- `wannier-1`, fixed in 6bb88ed4. In 1D and 2D the self-neighbour b-vectors along the padded directions now have zero weight. The author checked the selector: on chain nk=12, honeycomb nk=6 and honeycomb nk=[6,1] only the padded entries are flagged. On square_lattice nk=[1,6] (with search_shells=400, because setup refuses that mesh at the default) the entries with a periodic G and one k-point keep their weight. After the repair, at the default dis_num_iter=200, chain(2) tij=[1.0,0.3], num_wann=1, nk=12 converges to Omega_I=0.488681 (before: 0.559431, unconverged, with a warning), which is the oracle. Graphene with dis_froz_max=-1 converges to Omega_I=0.448608 at nk=6, 0.486154 at nk=8 and 0.526295 at nk=12, all oracle values. The author's runs bracket the iteration counts: chain between 60 and 80, graphene nk=8 between 100 and 120, nk=12 between 120 and 200. The docstring quotes the record's 90 to 170 and about 80, which its brackets agree with. The author did not re-measure the off-mesh error inside the frozen window.
- `wannier-2`, fixed in e7e8e784. Along the non-periodic directions the centres now come from the Wannier functions, and they are written into wannier_centres and g2.r. Ladder square_ribbon(2) with onsite 1 on one leg, bands=[0,1], nk=8: centres y go from [0,0] to [-0.5,0.5], and with a field 0.2*y the bands of hw differ from those of h by 1.0e-15 (before: 0.0482). Buckled honeycomb with sublattice imbalance 0.4, nk=6: full manifold z=+0.1667,-0.1667, and bands=[0,0] gives z=-0.0515, equal to the centroid computed from hw.wannier_functions (the oracle). The in-plane components do not change (-0.2357,0.4082). A spinful ladder and a disentangled three-leg ribbon also give their centres at the legs.
- `operators-spectra-1`, fixed in 0902b6a7. The layer projector and the callable/Potential operator are now +1 on electrons and holes, through _site_diagonal. On the audit case (multilayer_graphene(l=[0,0]), spinful, onsite 0.4, s-wave 0.2, k=[0.13,0.31,0]): - The weights of P0 now lie in [0,1], and max|w0+w1-1| = 1.2e-15 (it was 1.993). - The callable that is 1 on the top layer equals the layer-1 operator exactly. - The kdos of P0 plus P1 at E=-2..2 is [1.815, 10.695, 0.361, 10.695, 1.815]. This equals the total kdos, the oracle (it was [-1.558, 9.946, 0, -9.946, 1.558]). - lambda r: r[2] and "zposition" now give the same matrix (difference 0). - For a normal (non-Nambu) heavy-fermion Hamiltonian from H2HFH, the kondo_sites and dispersive_electrons operators are identical to the old add_onsite construction (difference 0). - rfunction2operator and density2operator had no caller and are deleted.
- `operators-spectra-2`, fixed in 8ed89b57. The integration now runs over one Brillouin zone, and the k-point is passed as a 3-vector. - Spinful square lattice with onsite 0.3 (the audit case): integrate (tol=1e-4) gives -1.346118 against mesh nk=100 -1.346155. The oracle 600x600 is -1.346113. Before the repair the integrate result was -5.3829. - Chain: integrate gives -1.2732395, equal to the analytic -4/pi to 1e-15. Before, it raised IndexError. - kp= is now honoured as the list of k-points of the mesh and random modes, and refused with integrate.
- `kpm-dos-ldos-6`, fixed in 92c23c9c. Spinless square lattice, delta=0.05: - E=0.4: 0.611937 against the converged oracle 0.61216. It was 0.60012. - E=-3.5: 0.123517 against 0.12372. It was 0.13397. - E=-3.8: 0.056446 against 0.05645. It was 0.06365. - The surface DOS at E and -E now agree to 1e-6. Before, they differed by 15% at |E|=3.8.
- `green-embedding-transport-1`, fixed in bd63b0ed. The default contour start is now emin=None: the Gershgorin lower bound of the spectrum, minus a margin, and -10 when that is lower. An explicit emin above the bound raises. The record's cases after the repair: (a) the hopping-6 chain gives 0.5000003 at half filling, against 0.5 (it was 0.313569). (b) The chain with an onsite -15 defect gives 0.995611, against 0.995614 (it was 0.004384). The new test (chain hopping 6 with an impurity -15) gives 0.8904346, against 0.8904354 extrapolated from finite chains of 401 and 801 sites (it was 0.098). A dissipative boundary selfenergy (Embedding(h, selfenergy=1.0), 6-site chain) keeps its old value 0.468062 at the default, because the start never rises above -10. An Embedded_Hamiltonian with a selfenergy of real part -15 on one site moves the start to -21.62 and matches the matrix-logarithm oracle to 2.6e-6.
- `green-embedding-transport-2`, fixed in 62de7312. The normal lead is chosen with didv._lead_is_superconducting on ht.Hl and ht.Hr. Without them it falls back to the electron-hole blocks of the intra and inter matrices, with a threshold of 1e-10 relative to the largest entry of the lead matrices. The author checked the fallback by hand: px gives True, a normal Nambu lead gives False, s-wave 2e-5 gives True. After the repair, the record's case build(P,N).didv at E=0.05 gives 3.999993, the value of build(N,P) (it was 6.6e-12). A weak s-wave lead (2e-5) next to an s-wave lead of 0.2 now counts as superconducting. With both leads superconducting, didv takes the Floquet-Keldysh route, so it no longer gives the BTK value 3.948. The author did not check that Keldysh value.
- `green-embedding-transport-3`, fixed in efd59d07. device_dos and dos_impurity divide by pi, and the surface family is untouched. After the repair, the record's 2-site cell at E=0.4: ht.get_coupled_central_dos gives 0.3248737, against the analytic 0.3248737 (it was 1.020621). dos_impurity gives 0.3248689, equal to Embedding.get_dos 0.3248689 (it was 1.020606). In the new test, the clean chain at delta=0.05 gives the same 0.1623774 from the junction get_dos, from dos_impurity and from h.get_dos with nk=2000.
- `backends-1`, fixed in 9d55d1d2 and ed44e14b. In chitk/chijax.py the energy denominators D are now formed in double precision and cast to the GEMM precision just before the product, the same way as in pairchijax. The k-sum of chi_matrix_kmesh_gpu now adds up in complex128. The case of the record (spinful honeycomb with add_rashba(0.2), add_exchange([0.1,0,0.3]), add_onsite(0.4), chiAB_q at q=(0.2,0.1), nk=6, T=0.05, 30 energies in [0.05,2.5], device default chi_prec=single, compared with CPU double) gives 6.0e-8, 1.1e-7 and 1.3e-7 relative at delta=1e-2, 1e-3 and 1e-4. Before, it gave 4.2e-6, 3.6e-5 and 5.5e-5; The author measured the last one myself as 5.49e-5. The error is now at the float32 rounding of the contraction and no longer grows as 1/delta. The new test is tests/chi/test_chi_gpu.py::test_single_precision_does_not_grow_with_small_delta, with a bound of 1e-6.
- `geometry-builders-1`, fixed in ef977725. The sublattice is [-1,1,-1,1] and alternates around the plaquette. The case after the repair: the largest s_i*s_j over the first-neighbor bonds, images included, is -1 for both the cell and bisquare_ribbon(2). The add_sublattice_imbalance(0.3) gap on a 12x12 mesh is 0.600 (it was 0.0447), which is the oracle 2m.
- `geometry-builders-2`, fixed in d3030fc7. The sparse branch keeps val != 0, and minimum_hopping is removed. The case after the repair: the sparse function build gives E(Gamma) shifted by 6*t2 = 0.003 and E(K) by -3*t2 = -0.0015. This equals the dense build and the analytic shifts to 1e-12.
- `geometry-builders-3`, fixed in 0028e83d. The else branch is t*exp(-1j*phi*pi). The case after the repair: the valence_TMDC(soc=0) bandwidth is 9.0 at t=1 and 18.0 at t=2 (it was 16.0), with no non-reciprocity warning. At soc=0.3 the bands at t=2 equal 2 times the bands at t=1 to 1e-12 at four k-points.
- `geometry-builders-4`, fixed in 90da77d5. a1=(sqrt2,0,0) is set and get_fractional() is called. The case after the repair: npairs=2 gives [-3.236,-1.236,1.236,3.236] at k=0 and 0 at k=0.5, which is the record's oracle. The test checks E_m(k)=4cos(pi k)cos(pi m/(2*npairs+1)) for npairs=3 at four k to 1e-12.
- `leaves-4`, fixed in 42fb9288 and 8f0ab19d. Factories: all ten with stale b now refresh it, and a_i.b_j=delta_ij holds to 1e-12 for every default factory and six ribbons. Consumers: commensurate_qmesh and commensurate_potential compute b from a1, a2, a3. The case after the repair: Lieb b=[[0.5,0],[0,0.5]] with leak 2e-16; zigzag honeycomb [[0.577,0],[0,0.333]] with leak 3e-16; rectangular kagome [[0.25,0],[0,0.289]], whose q.(4a)/2pi are integers to 4e-16. commensurate_potential(lieb_lattice()) now gives [0.333,-0.667,0.333]. Correction to the record: that 'after' oracle is normalized roundoff, not a potential. With the correct b1 the default C4 harmonic (cos pi x + cos pi y)/2 vanishes on all three Lieb sites (about 1e-16), and enforce_amplitude divides by that spread. So the value is not periodic and does not belong in the record as an oracle. The test uses r0=(1/2,1/2) instead, where the analytic potential is [-1/2,0,1/2] and periodic under a1 and a2. The repair turns this Lieb default from NaN into finite noise; see unresolved.
- `leaves-3`, fixed in 89c49986 and 1ae0c1b8. On the sparse path each edge comes from a walk of the shift, using smalleig with numw=4 and its dense fallback. The brief's method, partial_eigh with which=below/above, was not used, because the author measured it failing on a sparse metal: honeycomb 3x3 supercell with onsite 0.3. With k=1, ARPACK did not converge in 10000 iterations during the optimization. With k=4, krylov raised PartialDiagonalizationError (it missed the state at 1.80 twice). The case of the record: sparse get_gap was 0.2 and is now 1.0, equal to the dense path and to the analytic 1.0. Sparse conduction 0.8 and valence 0.2 now match the oracle.
- `leaves-5`, fixed in 006bd11d. The case of the record, the ferromagnetic chain with S=2, gave -2, 2, 6 at k=0, 0.25, 0.5 and now gives 0, 4, 8, which is 2JS(1-cos 2pi k). sqrt(S_i) is a zero mode of H(k=0) to 1e-12 for S=2 and for the cell with S=1 and 2.5, and it is the lowest mode. The bandwidth E(1/2)-E(0) is already 8 = 4JS before the repair, since the whole band is shifted by 2J(1-S). The bandwidth test fails on the old code only through its E(0)=0 line.

### Changes users will see

- `total_energy` of a mean field moves when part of the decoupling is off (`compute_cross`,
  `compute_dd`, `compute_normal`) or when a constraint removes a channel that h0 keeps; for the
  full decoupling it does not move beyond 1e-11.
- A supercell by repetition keeps every hopping, however long its range, and `get_supercell`
  carries the interaction `h.V` and `h.Vchannels` into the new basis. After `remove_spin` or
  `turn_spinful` from spinless, the interaction is dropped, and the BSE and the magnons refuse.
- `get_chi` of a Nambu Hamiltonian uses tau_z with a factor 1/2 as the density, and the spin
  response of a Nambu Hamiltonian uses the spin operators of the whole Nambu space with 1/2.
- The Berry curvature operator and `spatial_berry_density(integral=False)` change sign, so the
  colors of the Berry-colored bands flip; `h.get_chern(kmesh=...)` takes the spacing of each
  direction, and refuses a k-mesh that is not a product grid.
- The Wannier disentanglement in 1D and 2D converges in the default number of iterations, and the
  Wannier centres along a non-periodic direction are the centres of the Wannier functions.
- The embedded density matrix starts its contour below the spectrum, `emin=None` by default, and
  refuses an explicit `emin` above the lower bound of the spectrum.
- The junction DOS, its kdos and `dos_impurity` are divided by pi, as every other DOS of the
  package. Plots of `examples/transport/DOS`, `examples/transport/kdos` and of the embedding
  examples change scale.
- A junction picks the normal lead from every hopping of the leads, so a p-wave lead on the left
  is no longer taken as the normal one.
- The layer operator and an operator from a function of the position are +1 on the holes of a
  Nambu Hamiltonian; `total_energy(mode="integrate")` integrates over one zone; `surface_dos`
  counts the zone boundary once.
- `square_lattice_bipartite` and `bisquare_ribbon` have a Neel sublattice, so
  `mf="antiferro"`, `add_antiferromagnetism` and `add_sublattice_imbalance` change on them.
- A sparse Hamiltonian from a hopping function keeps hoppings below 1e-3; `valence_TMDC(t=...)`
  scales with t; `square_zigzag_ribbon` is periodic.
- The reciprocal vectors of ten lattice factories are no longer stale, which moves the k-path
  labels, the QPI q-mesh and the commensurate potential on them. The default rotation of a
  commensurate potential is the highest one the lattice allows (a C2 harmonic on a rectangular
  cell); an explicit n that is not periodic, a non-integer k in 2D, and a potential that is the
  same on every site are refused.
- `get_gap` refuses, on both paths, when no state lies on one side of zero at any k.
- The Holstein-Primakoff magnons of a spin model with spin length S different from 1, or with
  unequal spins, have their Goldstone mode at k=0.
- The single-precision device response forms its energy denominators in double precision, so
  its error no longer grows as 1/delta.
- The repairs of the open items below change these defaults too. A loop with `no_net_moment`
  and a U that changes from site to site converges to a different state, the stationary point
  of a functional. The dressed responses of a magnetized state take the charge and the spin
  together, so zz and nn move away from half filling, for instance zz from -0.100 to -0.0768 on
  a doped ferromagnetic chain. `get_densitychi_RPA` and `get_plasmon_bands` take `U=None` as the
  recorded onsite U of the state, at the temperature of the loop, and refuse a different U. A
  superconductor is dressed in six channels, refuses an interaction between sites in the charge
  calls and refuses the pole finders. The longitudinal zeros of a magnet are shared between
  `get_magnon_bands` and `get_plasmon_bands`. A loop that held its filling gives the response at
  a fixed number of electrons at q=0 and in 0D: zz at q=0 of the doped ferromagnetic chain goes
  from -0.0760 to -0.0389, nn at q=0 of a metal is zero for one site per cell, and a 0D state
  with a level at the Fermi energy loses its Curie term. A supercell divides the k-mesh that
  its loop recorded. `partial_eigh` takes a real matrix as a complex one.

### Left open by the repairs

- Fixed in 3c70a45a: the jax mean-field engine, `scftk/densitydensity_jax.py`, subtracted the
  double counting of the full decoupling, so `Vinteraction(use_jax=True)` with
  `compute_dd=False` differed from the numpy engine by the Hartree energy; the two agree to
  1e-10 now.
- Fixed in 0dbaf9ff: with `no_net_moment` and a U that changes from site to site, or a J whose sum
  over the neighbours changes from site to site, the total energy was the energy of no functional.
  The constraint projected the mean field only, mf = P K rho, and P does not commute with K when
  the coupling is not uniform. Now the loops also remove the net moment from the density matrix
  before they build the mean field, mf = P K P rho. P is a symmetric projection in the pairing
  sum mf_ij dm_ij, so this is the derivative of the interaction energy of the projected density
  matrix. There is no Lagrange field, as decision 7 of `ultra_long_range.md` asks. The
  Hellmann-Feynman slope on the 6-site chain with a U from 1.0 to 2.6 in a field of 1 misses by
  1.3e-10, where it missed by 1.9e-3, in Vinteraction, hubbard, VJinteraction (dense, sparse
  storage, collinear) and the jax fixed-point loop. Vinteraction_kpm at npol=400 misses by
  1.7e-9, where it missed by 1.9e-3. VJinteraction with KPM misses by 5e-7 (dense) and 1e-6
  (sparse), which is its floor: a uniform U gives 9e-7 and 4e-7. The open 6-site chain with U=2 and J1=0.4,
  a Rashba coupling of 0.3 and an exchange field (0.2,0.1,0.6) at filling 5/12, misses by 5e-9,
  where it missed by 5.8e-4. With a field of 0.5 along z alone the same U and J missed by only
  7.2e-6 on 131ee39e, so the size of the miss depends on the case. Also repaired: a Nambu chain with a pairing in h0
  (4e-3 to 3e-10), SzSz and SxSx with J1=0.8 on the open chain (7.5e-5 to 1.3e-10), and the
  ultracell, which equals the supercell "ed" to 1e-12 (2.2e-4 to 3e-11). A uniform U and the 6-site
  ring give the same converged Hamiltonian as before to 2e-15. The engines that compute only the
  entries the mean field reads (the sparse engine, the dense KPM, qtci) now compute the onsite spin
  block of every site when the projection is on. Without it, a U that vanishes on one site of the
  ultracell missed by 7.6e-4, and `test_ultracell_meanfield.py` now holds the ultracell to the
  supercell "ed" with U zero on two of four sites (its energy was 9e-2 off on 131ee39e). The qtci
  route equals the triangle route to 2e-15 with the projection, in the reviewer's run. With
  `onsite_blocks` forced off there the case moved by only 8e-11, so that run does not show whether
  qtci needs the switch.
- Fixed in cb214ecc: `ribbon.hamiltonian_ribbon` dropped the hoppings across the ribbon but not
  the matching cells of `h.V`; `bsetk/interaction.bare_interaction` now refuses an interaction
  whose shape is not that of the Hamiltonian, and reads a sparse `h.V` densely, which covers the
  read of `bse-2` (its other consumers of `h.V` are not checked).
- Kept, by decision: the RPA spin susceptibility treats `h.V=None` as no interaction and returns
  the bare response, which now happens after `remove_spin`. `RPA=True` is the default of the whole
  spin-response family, so a refusal would break every call on a Hamiltonian with no
  interaction, and the bare response is the RPA response at zero interaction.
- Fixed in 11f33568: `sculpt.set_xy_plane` rotated the lattice vectors and left the reciprocal
  ones stale.
- The sparse `szberry`, `valleyberry` and `szvalleyberry` still raise (`operators-spectra-3`).
- Fixed in 415e4218: the dressed spin response of a magnetized or triplet superconductor, and the
  charge RPA of a superconductor, had no vertex for the pairing fluctuations and were not
  conserving. On a Nambu Hamiltonian with an onsite interaction the charge, the three spin
  components and the real and imaginary part of the onsite pairing are now dressed together
  (`chitk/nambuchi.py`, now `chitk/channelchi.py`), with the vertex read from the decoupling
  of the loop: U/2, -2U, -2U,
  -2U, U/2, U/2. Attractive chain, U=-2, onsite 0.4, Zeeman field (0.06, 0.09, 0.08), T=0.1,
  nk=60, fixed chemical potential, against the finite difference of the loop converged again in
  the field. `get_densitychi_RPA` at q=0, w=0: -0.593892842, the derivative is -0.593892845;
  before, -0.588228828. `get_spinchi_full` along a generic direction: relative 1.7e-7; before,
  5.8e-2. At q=1/2, against the staggered derivative of the doubled cell: nn -1.1233763 for
  -1.1233764; before, -0.8976292. The residual of the kernel on the phase generator is 4e-11
  for a loop tolerance of 1e-10. |chi_nn(q=0, w=0.3)| is 7e-6. The vertex of the charge alone
  with the U and the temperature of the loop gives 0.66 there; the public call before the build
  gave 0.42 with its defaults (U=0, the bare response) and 0.73 with U=-2 and its default
  T=delta. The singlet case of
  `chi-2` does not change (zz = -0.037978286197). What changed in the interface:
  `get_densitychi_RPA` takes `U=None`, the U of the loop on a Nambu Hamiltonian, and refuses
  another U there and an interaction between sites; `get_magnon_bands`, `get_plasmon_bands`
  and `get_rpa_kernel_poles` refuse a superconducting Nambu Hamiltonian; at q=0 the entry at
  w=0 is the static response. The wording of this item, the vertex of what the loop kept, was
  not followed for a constrained loop (`constraints=`, `compute_anomalous=False`): the vertex is
  the one of the full decoupling, as the spin response already had it, because the converged
  Hamiltonian does not record the constraints, and because a state held by `no_magnetism` or
  `no_SC` then shows its Stoner or pairing instability. It differs from the derivative of the
  loop for a gap set by hand with a loop that keeps no anomalous term. The derivation, the
  measurements and what is left unbuilt (the pole finders, bonds, half filling) are in
  `nambu_generalized_rpa.md`.
- The code review of 415e4218, repaired in c963fbb5. The static rule compared the frequency with
  zero exactly, so the middle of `np.arange(-0.3,0.31,0.1)`, 5.6e-17, got -0.01025 where the
  static response is -0.59356; it takes |w| below 1e-12 now. The charge is conserved only on
  the k-mesh of the loop, and the response took its own default: on the attractive chain
  converged with the defaults of the loop (nk=8), |chi_nn(q=0)| was 0.46 at w=0.02 and 0.80 at
  w=0.3 on the default nk=60 of the response; a superconductor now takes the nk of its loop
  when nk is not given, and gives 1.6e-4 and 1.7e-5 (delta=0.1). A Nambu Hamiltonian without a
  condensate behaves again as on a18f52cc: the static rule, the U and the k-mesh of the loop,
  the refusal of a U that differs and of an interaction between sites, and the refusal of the
  pole finders all hang on one test, `is_superconducting` of that module. Its threshold was an
  absolute 1e-10, below the pairing that a loop at its default tolerance leaves above the
  critical temperature (2e-6 on the attractive chain at T=0.8), so `get_magnon_bands` raised
  on a normal state; it is now 1e-4 of the largest entry of the Hamiltonian, since the
  Hamiltonian does not record the tolerance of its loop. What a normal Nambu state keeps from
  the build is the six-channel vertex of its onsite U. The test of the derivatives at q=0 now
  has two sites with different onsite energies and a different U, and a field on one site: with
  the site order of the vertex reversed on purpose it fails by 5.6, where the tests on
  equivalent sites passed. Stated and not repaired here, and refused since 14 December 2026 (see "Second repair pass"): the grid response of a loop of
  `integration="triangle"` or `"kpm"` does not conserve the charge (at nk=12, at w=0.02 and
  0.3: 2.4e-4 and 1.6e-5 after "ed", 0.92 and 5.6e-2 after "triangle", 0.43 and 3.8e-3 after
  "kpm" with tol=1e-6). A second pass of the review found two more. The scale of the threshold
  of `is_superconducting` was the largest entry, onsite energies included, so a vacancy written
  as an onsite energy of 1e4 on one site of a 2x2 square supercell (U=-3, pairing 0.83) was
  classed as normal and got the bare response; the scale is now the largest hopping. And a
  supercell of a converged Hamiltonian kept the `h.nk` of its unit cell: the doubled cell of a
  chain converged at nk=8 gave |chi_nn(q=0)| = 0.32 at w=0.02; the supercell builders now divide
  the recorded mesh by the repetitions, and drop it when a repetition does not divide it or the
  cell is tilted, and the same call gives 1.5e-7.
- Repaired on 13 December 2026, found on the way of 415e4218: the dressed zz and nn of a
  magnetized normal state away from particle-hole symmetry lacked the coupling of the spin to
  the charge. The vertex of `get_spinchi_full` had the spin alone and the one of
  `get_densitychi_RPA` the charge alone, and the bare response mixes Sz with n in any
  magnetized state. The two are now blocks of one response of four channels per site (n, Sx,
  Sy, Sz), with the vertex U/2, -2U, -2U, -2U read from the decoupling of the loop, built by
  the same functions as the six channels of a Nambu Hamiltonian (`chitk/channelchi.py`, which
  was `chitk/nambuchi.py`). Ferromagnetic chain, U=4, onsite 1.0, T=0.1, nk=100, `mf="ferro"`,
  fixed chemical potential, the calls with their defaults: `get_spinchi_full` gives
  zz = -0.076807971, the finite difference of the loop is -0.076807977, and before it was
  -0.100013688; `get_densitychi_RPA` gives nn = -0.189552349 for -0.189552349, and before
  -0.153854252. Against `chitk.pairchi.pair_chi_rpa` at finite q and frequency on a canted
  two-site chain the spin block agrees to 2e-15 and the charge to 3e-16. Half filling for a q
  on the k-mesh, every transverse response of a collinear state and every state that is the
  same for the two spins are unchanged to 4e-16. At half filling for a q off the k-mesh the
  k-sum breaks particle-hole symmetry and the numbers move with it (Neel chain, U=3, q=1/3,
  nk=20: nn by 0.75 of 1.41; nk=200: 1e-5), to the values of the pair basis. What changed in the interface: `get_densitychi_RPA` and `get_plasmon_bands` take
  `U=None` as the recorded onsite U on every Hamiltonian, at the temperature of the loop, and
  refuse another U; `get_magnon_bands` and `get_plasmon_bands` scan the zeros of the kernel of
  the four channels and share them, each zero going to the scan whose block holds most of its
  mode; a Nambu Hamiltonian without a condensate gives the response of the plain one, so the
  default `get_densitychi_RPA` no longer jumps at the critical temperature (attractive chain,
  U=-2, q=0, w=0: -0.59356 at T=0.1 and -0.65005 at T=0.4, where the default gave -0.39396).
  One test asserted the old number and was corrected: the summed dressed trace of the island
  with a partly filled doublet in `tests/chi/test_spinchi_rotation.py` was 107.32 with the
  vertex of the spin alone and is 190636, which the pair basis confirms. This is the response
  at fixed chemical potential, where the number of electrons of the doublet fluctuates and
  half of its Curie term stays; the loop of that island held the filling, and at fixed filling
  the response is 106.42. The maintainer decided on the same day that a loop that held the
  filling gets that projection, and it is built: the dressed responses of such a state hold
  the number of electrons at q=0 and in a 0D Hamiltonian, the island gives 106.42, and zz at
  q=0 of a ferromagnetic chain held at its filling is -0.038949124 for a derivative of that
  loop of -0.038949134, where the loop at fermi= gives -0.076043 (`nambu_generalized_rpa.md`,
  "The loop that held its filling"). The docstring of
  `spinchi._is_site_local` called the coupling 2e-5 on a half-filled Neel chain. With
  particle-hole symmetry it is 1e-14 for a q on the k-mesh, and the docstring now says so. The rules, the measurements, the cost and what is
  not built (`responsewinding.spin_kernel` and `kernelchern.spin_rpa_kernel` keep the vertex
  of the spin alone) are in `nambu_generalized_rpa.md`, "The normal state in four channels".
- Fixed in 7c4019b2 and aba9dbe7: `partial_eigh(k=1, which="nearest")` did not
  converge on a level split into copies 3e-8 apart. The Krylov space of ARPACK had 4 vectors for
  one state, and a k that cuts close copies leaves ARPACK at its machine precision without
  convergence. The space now has at least 20 vectors, and ARPACK that does not converge in 300
  restarts gets twice the states, up to three times. For `which="above"` with k=4 two causes were
  found. A level just below the shift, 1e-13 to 3e-10 of |m| away, made the check warn and
  return the states unchecked; the check now runs outside such levels. A level on the moved
  shift up to rounding made the check raise for states that are not there, and once gave a
  wrong set with no error; such a level now moves the shift once more. A level 1e-15 below the
  moved shift at a Fermi point of the metal gave the message of the record, "above", k=4,
  "missed the state at energy 1.254 twice". The raise did not come back along the walk of
  `get_gap` itself, so that the walk met this case is likely but not shown. A level of many copies 1e-11 below the shift can still make the check
  warn: on the triangular 6x6 supercell the 30-fold level in 5 of 6 calls, the three 12-fold
  levels in 1, 4 and 0 of 6 (`krylov_eigensolver.md`, "Repaired after bug audit 12"). After a
  review, 9cb4ba0b makes the Chebyshev filter select with the same moved shift as the dense path
  and the factorization, and gives a real matrix to ARPACK and the block solver as a complex one:
  the real driver of ARPACK raised in 45 of 162 calls with the shift on a level of 4 or more
  copies. `get_gap` keeps its walk of the shift.
- Refreshed in a5e665d4 to d8d8a892: the guide and the notebooks quoted numbers the repairs move: the Berry values and figures of
  `documentation/guide/operators.md`, the default density of `get_chi` in
  `charge-response.md` and `reference-hamiltonian.md`, the warning of the disentanglement in
  `wannierization.md` and its notebook, and the suite count of `CLAUDE.md`, which grows by the new
  test files. The suite now collects 1392 tests.
- Removed in 3798fa39, dead code found on the way: `sparsemeanfield.get_dc_energy` and
  `get_dc_energy_anomalous`, `multicell.basis_change`.

## Second repair pass, 14 December 2026

The crashes, the silent misuses and the minor items that the first pass left were taken up on
14 December 2026 on the branch `open-items-fixes`. Findings 39, 41, 42, 46 and 55 were each
repaired by one agent in its own worktree and read by a second agent, which rebuilt the cases
with its own oracles. The small items were repaired in the main session. Each new test failed
on a copy of 9841460e. Findings 27, 28, 30 with 38, 32, 34, 35, 37, 44, 48, 49, 52, 56 and 58 got
no new test, since they have no physics to check or the old route already gave the right number
by a slower path; each was checked with a script on the case of its finding. The whole suite on
the merged branch, on a cluster node at 4 threads with `--run-slow`, gave 1403 passed, 3 skipped
(dmrgpy and wannierberri are not installed there) and 1 failed, `test_no_old_keyword_is_passed`,
which reads `README.md` and was not staged; it passes locally. It took 40 minutes, with the
examples staged this time, so it does not compare with the 23 minutes of the first pass. After the
second read, on the final tree, another node gave 1404 passed, the same 3 skipped and the same 1
failed, in 28 minutes.

| Finding | Commit | What changed |
|---|---|---|
| 39 | bd67b6db | The spinon occupations of `kondo_spectrum` take the temperature of the loop (`mean_field_temperature`), T for a plain h. The uniform chain of the guide moves from 0.0005 to 0.0012 at zero bias, the trimers with an exchange of 0.3 from 0.018 to 0.05. |
| 41 | 070ca2f2, 13dad3ea | The default subspace of the QGT refuses a metal on a k-path or a k-mesh. The reference count and the check come from one set of eigenvalues, so a single k-point never refuses (the Lieb flat band at k=(0.1,0.2) gave +2.7e-15 in one solver and -5.8e-16 in the other), and a band within 1e-12 of zero counts as empty. |
| 42 | cd7f1187 | The dI/dV and kappa maps of an Embedding built with `nsuper` use its defect supercell. An `nsuper=` of the call composes with the one of the object, as in `get_ldos`. |
| 46 | b34b1e5b | The real-space impurity QPI of a Nambu h takes the electron part, as the T-matrix QPI does. It equals the T-matrix QPI to 3e-13 with pairing. `h.get_ldos` keeps the whole site by default. |
| 55 | 1527008c, f3e999b5 | One unit for `add_bfield`, flux quanta per unit area. `add_peierls` is bit for bit the same; the in-plane field of a given b is half of what it was, and the three examples and one test pass twice the value. |
| 58, 56 | d9acb0b6, c8c514ab | Dead code removed. |
| 52 | 022bc5ff | `read_multicell_hamiltonian(skip_win=False)` raises only on a size mismatch. |
| 50 | 761cfe9e | A product with no block on the cell 0 has a zero intracell matrix. |
| 48 | b6dc9faf | `set_enabled(True)` restores the numba and BLAS threads of before. |
| 36 | 81ef7f51 | The KPM route of `set_filling` takes the Chebyshev Fermi count of the whole spectrum. |
| 37 | a9f692a2 | `add_tensor_2d` stores real tensors. |
| 44 | 48ba372a | The registry entries pass `fun` and `delta` on. |
| 34, 93 | 2bdaef1c | The filling of a spinful Nambu h divides by the k-points in hand, with one product for the electron weights. |
| 54 | f38dd70e | `dos_site_kpm` contracts the moments at the energies asked for. |
| 31 | 596b1e97 | `localspinchi` at T=0 (a step, f'=0) and for a q of two components. |
| 43 | 087ca304 | `selected_bands2d` resolves a degenerate level with its first operator. |
| 27, 28 | 03d8ab0e, 7cda1085 | `turn_spinful` and `is_zero` stay sparse; a 20000-site chain turns spinful and Nambu in 308 MB. |
| 30, 38 | c922c8bc | `imode="adaptive"` of `chiAB_q` removed, it could not run. |
| 35 | 63b23469 | Spinless multilayer ribbons, and `rtype="armchair"` refused. |
| 32 | 1185e00e | `get_wannier_hamiltonian` of a sparse h, equal to the dense copy. |
| 49 | ed2931c4 | The unpredicted Broyden step goes along the residual F(x)-x. |
| 33 | 19e35f11 | The operator Berry curvatures on a sparse h apply the operator to B w; dense and sparse agree to 1e-13 with Sz not conserved. |
| 53 | 80550ed3 | `get_total_energy_kpm` is Tr(H rho) on the trace moments with the occupation coefficients of the density matrix: -2.158831 against exact -2.158834 on the record's case (it was -2.166745). The dense and sparse KPM routes of `VJinteraction` agree to 1e-6 (they were 1e-2 apart). |
| dense KPM loop energy | 8230b109, 6fd41cf2 | Found on the way of open item 1: the dense KPM loop summed the levels below zero of a Hamiltonian at the Fermi level of the KPM count, so a partly filled degenerate level counted as full or empty (1.1e-2 on the flake at 16.5 electrons). It now takes the energy rule of the exact engine at the temperature of the loop, and the two engines agree to 1e-7 at T=0.05 and 0.2. |
| charge of a triangle or KPM superconductor | c4de31b8, 9be4182e, f4ec224b, 433b9306 | The converged Hamiltonian records the integration of its loop, and the dressed response of a superconductor from a triangle, KPM, qtci or ultracell loop raises `NotImplementedError`; its pairing is not a fixed point of the grid sum (zero-mode residual 7.7e-3 after "triangle", 2.7e-11 after "ed"). Creating the Nambu spinor clears the record, so a gap set by hand after a normal loop is served as before. Measured and not built: the bubble on the weights of the loop, and a silent second loop of "ed" (`nambu_generalized_rpa.md`, "The sum over the mesh of the loop"). |

A second read of the commits of the main session found five more, repaired on the same branch:
the sparse `szvalleyberry` acted as sz V B and not V B sz, and failed on a Kramers doublet
(the composite operator now carries its factors, dense and sparse agree to 1e-13); a band edge
within 1e-12 of zero left the QGT an empty subspace with no error (refused now); the KPM route
of `set_filling` dropped `delta` (it now sets the polynomials as in `get_dos`); `dos_site_kpm`
failed on a single energy; and the product of two Hamiltonians with no block at all raised.
The Broyden sign got the test of a random contraction, which fails on the old sign.

The readout of the dense KPM loops (a23c5b0d, c8c75bb8): at a held filling the returned
Hamiltonian sat at the Fermi level of the KPM count, so a partly filled degenerate level read as
full or empty (18 electrons for 16.5 on the flake, 3 for 2.5 on a ring). It is now shifted to
the Fermi level that holds the charge on its own levels at the temperature of the loop, as the
exact engine leaves it, and the dense `VJinteraction` route keeps the filling of its loop at T=0.
The sparse KPM loops keep the defect, since the shift needs a diagonalization
(`sparse_kpm_mean_field.md`, "Still open, the same readout for the sparse loops").

Already repaired before this pass: 40 (cb214ecc).

Left open, each with the reason:

- 26: the 3D Hubbard width of the rotor spectral function needs a new stopping rule (the
  Richardson estimate, a target of 1e-2, or a memory cap); a choice of the method.
- 29: the sparse `h.V` of the KPM engine in the BSE wants a sparse path through
  `bare_interaction`, `_fold` and the real-space TDHF, not a dense copy.
- 45: `Geometry.shift` recenters a periodic geometry. Its one caller that relies on the shift,
  mode "th" of `specialhamiltoniantk/decorated.py`, calls `g.shift(-g.r[2])` to center the
  potential on a site, which is the wrong sign as well and does nothing today. Repairing
  `shift` alone moves that geometry to neither the old nor the intended place, so the two go
  together and change the output of the decorated Hamiltonian.
- 47: repaired on 14 December 2026, see "The mechanical items" below.
- 51, 57: the memory of the triangle SHG catalogue and the device density matrix of the normal
  loop, both performance.
- `chiAB_q`: the dead `getk` and its helpers were removed on 14 December 2026, see "The
  mechanical items" below.
- `kondo_spectrum` after a loop at exactly T=0: `h.temperature` is 0.0, as for a plain h, so the
  spinons take the electrode T. A loop at the default 1e-7 is right.
- `moment_spinchi` of the Kondo lattice keeps T=delta, the documented convention; whether it
  should follow rule 3 is for the maintainer.

## The mechanical items, 14 December 2026

The items of this record and of the older ones that need no choice of method were done
together on 14 December 2026. The workstation did not resolve, so the checks ran in one job on
a cluster node and the small ones on a laptop. The affected test folders (`tests/chi`,
`tests/topology`, `tests/parallel`, `tests/green`, `tests/kdos`, `tests/transport`,
`tests/keldysh`, `tests/strain` and `tests/scf/test_vr_distance_cut.py`) gave 340 passed and 10
skipped. On the final tree, the folders that reach `distance_cut_interaction` or the dense
Green's function (`tests/scf`, `tests/bse`, `tests/classicalspin`, `tests/latticegas`,
`tests/latticeising`, `tests/ultracell`, `tests/spinon`, `tests/magnon`,
`tests/kondotunneling`, `tests/kdos`, `tests/embedding` and `tests/green`) gave 412 passed and
10 skipped, and `tests/documentation` passes. The whole suite was not run. No test was added, since each item is a crash or a thread count with no physics of
its own; each was checked on its case.

- 47: the batched decimation kernel sets the numba thread count of the thread that enters it,
  with `parallel.set_numba_threads()`, inside the lock it already takes. On the case of the
  finding, with four threads at launch, the main thread and the two `ThreadPoolExecutor`
  threads enter it with 1 thread after `set_enabled(False)`, and with 4 after
  `set_enabled(True)`. Before, the two lead threads had 4 in both cases.
- `chiAB_q`: `getk`, `chiAB_jit`, `chiAB_weights_jit`, `_site_average` and `_site_orbitals`
  removed, none had a caller after `imode="adaptive"`.
- Found by running the examples that raise, and in no record: the Green's-function Berry
  curvature crashed on a sparse Hamiltonian, since `get_gk_gen` returns a lazy `Operator`
  there and `berry_green_generator` inverts the average of four of them. `dOmega_dE`,
  `dOmega_dE_vertical`, `chern_density` and the spatial map of `Omega_rmap` raised
  `TypeError`. They now take a dense copy, as `berry_green` already did. On a 2x2 Haldane
  supercell the sparse and the dense results are the same bit for bit (the map at one energy,
  `dOmega_dE` = 1.1568592051 in both, the vertical segment), and the map with the valley
  operator at a generic k agrees to 1e-16 at E=-0.4 and -1.2, where it is of order 1 to 2.
  The same lazy `Operator` came
  out of `h.get_gf()` of a sparse 0D Hamiltonian, which `Embedded_Hamiltonian.get_gf` then
  inverts, and out of the green mode of `kdos_bands`, which raised. Both take the dense copy
  too. The sparse and the dense results are equal, and the green mode agrees with "ED" to
  5e-15.
- A list `Vr=[1.0]` reached the multicell builder and raised about an `rcut` that the caller
  never gave. `distance_cut_interaction` now refuses anything but a function and names
  `V1=`, `V2=`, `V3=` for the shells.
- The refusal of the lead check in `greentk/rg.py` printed the smallest residual and the
  smallest causality violation, which could come from the two different candidates, so it
  read "best residual 8.21e-15, best causality violation 1.40e-11, both required below
  1.0e-03" for `transport/N_TSC` on the machine of the list of 13 December, and still raised.
  Both numbers cannot come from one candidate, since that candidate would have passed. It
  also never printed the causality of the rebuilt bulk Green's function. It now gives both
  numbers of the candidate closer to passing. At this lead state the numbers depend on the
  machine: on a cluster node the decimation gives a residual of 8.66e+09 and a violation of
  1.40e-11, the fixed point 7.38e+19 and 1.1e-10, and the message quotes the first pair.
- Seven examples ran with old calls and run now: `0d/kekule_scf`, `1d/chi_VS_pmchi`,
  `2d/berry_valley_map_tbg` (the sparse Berry map above), `2d/fit_bands`,
  `2d/hopping_renormalization_V1` (`V1=1.0` for the list), `transport/graphene` and
  `transport/spin_conductance`. Each takes 5 to 29 s with a warm numba cache on a cluster
  node, so they are rows `slow`. `readme_examples/impurity_surface_QSH` started with
  `raise # not used` and was deleted. `transport/bias_anomaly_2dTC` gets past its old keyword
  and then meets the refusal of the lead at E=0 and
  delta=1e-8, as `N_TSC` and `bias_anomaly_T_dependence` do. Its old `lc=` set `scale_lc`
  of the lead that `build(h1,h2)` then called left, which was `h2`; `build` now puts `h2` on
  the right, so the example passes `scale_right_coupling=0.2`. Since the example still raises,
  no run shows the result of this coupling. These three, and the two
  Berry phases of a gapless k-path, need a choice of parameters and stay `fails`.

## Refuted or already recorded

- `topology-4`, The Berry curvature map and path are in the lattice gauge, not point-group symmetric, while the QGT defaults to the atomic gauge (`topology.py`): known. The numbers reproduce: the Wilson map is the lattice-gauge curvature and is not C3 symmetric. It is recorded as an open inconsistency: notebook_physics_review.md, 'What is still open', says 'Conventions still inconsistent: get_berry_curvature returns the lattice-gauge curvature (topology 07 explains it)'. audit_open_decisions.md records the decision of 25 September 2026 for the quantum geometric tensor only (gauge='atomic' as the default, 'lattice' kept), and the module comment of topologytk/qgt.py states that the lattice-gauge curvature is not C3 symmetric. What is still missing is the decision for the map and the path, and a sentence in their docstrings and in topological-invariants.md, which do not name the gauge.

## Coverage of each area

- `scf-core`: Read in full: meanfield.py, scftk/densitydensity.py, scftk/spinspin.py, scftk/superscf.py, scftk/sparsemeanfield.py, scftk/mfconstrains.py, scftk/convergence.py, scftk/densitydensity_kpm.py, scftk/broydenmixing.py, scftk/fieldacceleration.py, scftk/potentials.py. Followed calls into densitymatrix.full_dm, full_dm_accumulate, full_dm_accumulate_sparse_with_fermi, htk.eigenvectors.peigh_bloch, superconductivity.build_nambu_matrix, sctk/reorder.py and multihopping.is_hermitian.

Checks run against independent oracles, all clean: (1) the total energy of VJinteraction (U, V1, J1, J1x, J1y, J1z, collinear=True), Jinteraction, SzSz, SxSx, SySy, Vinteraction and hubbardscf on a 6-site open chain. The oracle is a Hartree-Fock functional written by hand from the eigenvectors, with a stationarity slope of order eps^2 and a control with a factor 2 on the Fock term. Agreement is 1e-15 to 6e-12. (2) The same check on periodic cells: a canted honeycomb Neel state with U, V1, J1, J1x and J1y, and a two-site chain, with the bond (d != 0) Fock terms of the rotated exchange channels written through the Fourier transform. Agreement is 2e-12, and the collinear route equals the full one to 4e-16 in H. (3) Bogoliubov-de Gennes states on the 0D chain at a fixed filling and at a fixed mu, with U, V1, J1, J1x, J1y, J1z and pwave or swave guesses, through VJinteraction and Vinteraction. The oracle is a functional written from the Nambu spinor (c_up, c_dn, c_dn^dag, -c_up^dag) with the pairing contractions of the exchange. Agreement is 1e-10 or better, and every state is stationary. (4) The sparse storage of the exact loop against the dense storage, with limits.sparse_mean_field_dimension set to 4: J1, a string guess, no_inplane_magnetism, time_reversal and an array filling all agree bit for bit to 1e-14. (5) Function level: sparsemeanfield.interaction against _build_density_v and _build_v (V1/V2/V3, Vr and Jr with the self pair, on honeycomb, a two-site chain and the square lattice); the sparse get_mf_bdg, get_dc_energy and get_dc_energy_anomalous against the dense ones on the density matrix of a generic Nambu Hamiltonian; the needed_entries mask with blocks=True, also through the x rotation. All agree to 1e-15 or exactly. Not findings: the T=0 band energy with a finite-T density matrix (recorded as a convention in bug_audit_6.md and bug_audit_5.md), the T=0. path of Vinteraction (densitymatrix guards delta), and the SzSz/SxSx BdG runs that did not converge. Not run: the KPM, ultracell, qtci and triangle routes (the KPM energy tail at densitydensity_kpm.py:400 was only read), the scipy solvers, a periodic BdG state with bond pairing from J (only 0D was checked for J pairing), fieldacceleration.py, potentials.keldysh, and the jax engines (assigned to another agent).
- `kondo-anderson`: Read in full: src/pyqula/scftk/kondolattice.py, src/pyqula/scftk/andersonlattice.py, src/pyqula/kondolattice.py, src/pyqula/andersonlattice.py, src/pyqula/spinon.py, and in src/pyqula/kondotk/ rotor.py, rotorspectrum.py, pairs.py, compositespectrum.py, cotunneling.py, momentchi.py, spinonchi.py, spinonspectrum.py and thermal.py (__init__.py is empty). The agent also read src/pyqula/scftk/fieldacceleration.py, the helpers of dostk/simplexdos.py and dmtk/simplexdm._step_fraction that hubbard_widths calls, temperaturetk/defaults.py, convergence.dm_charge and Hamiltonian.shift_fermi, because the area calls them. Not reached: chitk/localspinchi.py (the bubble behind momentchi), the VJinteraction engine of scftk/spinspin.py behind SpinonHamiltonian, and chitk/kernelchern.py. The agent grepped open_items.md, bug_audit_8.md to bug_audit_11.md, anderson_lattice.md, kondo_bonds.md, kondo_tunneling.md, kondo_composite_fermion.md and spinon_response.md before reporting. The density-matrix-entries optimization of the Kondo loop (bug_audit_8, branch held/kondo-dm-entries) and the 3D cost of get_moment_spinchi (open item 4) are recorded, so the agent did not report them.

Checked by running, all fine against independent oracles:
- AndersonLatticeHamiltonian on the square, honeycomb (non-orthogonal, nonlocal V(rc, rm)) and cubic lattices, and in 2D with a Zeeman field and electrons=1.7. The fused dimensionality is kept. The constraint n_s = 1 + <L> holds to 1e-8 from the density matrix at h.temperature. X equals the rotor X. A agrees with an independent k-sum of <c^dag_{c,R} s_m> to 1e-7.
- KondoLatticeHamiltonian in 2D and 3D, with Zeeman fields at fermi= and at conduction_electrons=. n_f = 1 from the density matrix. V agrees with an independent -J/2 sum <c^dag f> to 1e-7, also for first-neighbor J bonds on the triangular lattice (2.7e-9). The conduction count agrees with the density matrix.
- Energies by finite differences: Kondo dOmega/dmu = -N (8e-9), Anderson dOmega/dmu = -N with tff and a field (2e-9), Kondo dF/dN = mu (3e-5) and Anderson dF/dN = mu (3e-7).
- constraint_hessian against finite differences with and without a field, with HESSIAN_ELEMENTS forced small so that the new blocks of moments are used: 3e-9.
- Sum rules: the residues of G_inc equal 1 - Z to 1e-10 (honeycomb with tff and a field, square with ef=0.7). Integrated A_ff and A_cc in 2D and 0D, and A_cc of the 3D Kondo composite spectrum, agree with 1 up to the Lorentzian tails.
- Sparse conduction Hamiltonians for both classes. The 3D Kondo composite, cotunneling and moment susceptibility at q, and the 3D Anderson spinon susceptibility at q, run.


- `core-hamiltonian`: Read in full: hamiltonians.py, multicell.py, multihopping.py, algebra.py, algebratk/hamiltonianalgebra.py, algebratk/krylov.py, algebratk/chebfilter.py, algebratk/gaussinv.py, algebratk/matrixcrop.py, algebratk/sparsetensor.py, algebratk/unitary.py, htk/bloch.py, htk/kchain.py, htk/eigenvectors.py, htk/supercell.py, htk/g2h.py, htk/mode.py, htk/modify.py, and the small htk modules (canonicalphase, cdw, dummy, extract, fusion, green, hamiltonianmodify, matrixcomponent, symmetry, write). Skimmed supercell.py (geometry builders, not exercised beyond get_supercell). Not read: htk/eigenvectorsjax.py and algebratk/chebfilterjax.py (excluded). Checks the agent ran: the repetition and matrix supercells against band folding with a long-range hopping; the interaction carried by both supercell paths against folding of the BSE; partial_eigh with arpack, block, chebyshev and dense on the spinful honeycomb 6x6 supercell at Gamma (k cutting the 8-fold and 30-fold levels, shift on a level, below, above, lowest, highest, fewer states below than k). arpack and dense agree; the block solver raising with the shift on a level and chebyshev raising where dense wraps to the other side are both recorded in krylov_eigensolver.md, so no finding. Also checked: a sparse plus a dense Hamiltonian (bands and KPM DOS work, no finding); MultiHopping.get_dagger and is_hermitian on sparse matrices (fine); get_dense on a dense Hamiltonian shares geometry and data with the original, but the agent found no internal caller that mutates them after the call, and get_gf leaves the geometry unchanged; Hamiltonian products (only the missing (0,0,0) case fails). Read and judged not a finding: the absolute 1e-7 cut of the imaginary part in algebra.eigh (get_bands resolves degenerate levels with the operator, so the agent found no wrong number); the absolute 1e-7 filter of hoppings in hk_gen (affects only hoppings below 1e-7); get_eigenvectors(sparse=True) with numw=None raises TypeError (no caller does this); the deepcopy of get_dict and get_hk_gen on a non-multicell Hamiltonian (already noted at the SCF site in number_of_sites, read but not timed); the extra copies of add_hopping_dict (recorded in mean_field_survey.md). Not run: the effect of the carried Vchannels on the magnon routines; the 'below' wrap seen from topologytk/occstates.py (outside the area). No timing was taken on this machine; the three timing scripts were checked once with AUDIT_SMALL and give maxdiff 0.
- `linear-optics`: The agent found no correctness bug in this area. The three findings are optimizations, each a candidate with a timing script.

Read in full: conductivitytk/kubo.py, conductivitytk/kpmkubo.py, conductivitytk/kubowindow.py and conductivitytk/excitonicoptics.py. In conductivity.py the agent read lines 1 to 1014 and 1130 to 1300; lines 1015 to 1129 (the nonlinear entry points) the agent did not read. In kubosimplex.py the agent read lines 1 to 420 and 1130 to 1292. Lines 420 to 1130, the internals of the source kernel, the agent did not read; The agent only exercised them against the direct simplex kernel.

Checks that ran and found nothing wrong:
- Onsager relation, sigma_ab(t2) = sigma_ba(-t2), on a metallic Haldane model with a staggered onsite: grid 1e-15, triangle 9e-16, KPM with the exact trace 1e-15.
- Spinful copy (turn_spinful) against twice the spinless model: 1e-15 on the grid, the triangle, the KPM optical and dc routes, drude_weight and sum_rule_weight.
- Supercell against primitive cell: a 2x2 supercell at nk=6 against the primitive cell at nk=12 on the grid gives 1.3e-15, with equal Drude and sum-rule weights. A KPM 3x3 supercell at Gamma against the primitive cell at nk=3, with the same scale, gives 9e-16.
- f-sum identity W = D + interband weight on a Haldane metal at nk=30, T=0.1: 0.348491 on both sides.
- KPM consistency:
  - fermi= against shift_fermi: the optical tensor agrees to 7e-16, and Bastin and the sum rule are equal.
  - KPM sum_rule_weight against the band route: 0.345759 against 0.345762.
  - Exact-trace moments against exact_moments: 3e-15.
  - KPM with the Lorentz kernel against the grid: within a few percent.
- Band window:
  - nv/nc on the grid and the triangle, through the subset eigh and through the shift-invert path (densedimension patched, 50 orbitals, partial_eigh really called), against the dense window: 1e-14 to 4e-14.
  - The windowed result equals the full sum restricted to its band range to 2e-16, for both window forms, in an insulator and in a metal.
  - With ewindow=1, Re sigma_xx and Re sigma_yy stay within 0.3% of the peak of the full result at omega <= 0.5, and the difference falls with delta. Re sigma_xy is off by 7 to 35%, which is the documented truncation of the reactive part.
- Excitonic linear response with kernel='none' against the interband Kubo at T=0: spinful Rashba plus exchange 1e-15, turn_spinful 1e-15, square 2x1 5e-18, 1D two-site chain 6e-16.
- Simplex source kernel against the direct kernel, within 1e-12 of the peak: a 2D spinful metal with negative, far and single frequencies, delta=1e-5, w=0, plus a 1D and a 3D case.
- Sparse-mode Hamiltonian (turn_sparse): grid, triangle, qtci, window, KPM, Drude, sum rule and dielectric all match the dense one.
- Hall conductivity of a spinful Haldane model with Rashba and exchange: the antisymmetric sigma_xy(0) against the Berry-curvature anomalous Hall conductivity (grid, nk=60, T=0.05). Insulator 1.99973 against 1.99976, metal 1.65616 against 1.65621. Triangle 1.9945 and 1.6500, KPM Bastin 2.006 and 1.656.
- KPM Drude peak at w=0 in a converged 1D chain:
  - The Lorentz kernel tends to D/delta (ratio 1.058 at delta=0.3, 1.018 at 0.12).
  - Singleshot gives 3.0777 against D/delta = 3.0784.
  - The Jackson kernel sits 9 to 14% above its Gaussian estimate, shrinking with delta (line shape and npol rounding).
- Crash cases: 1D and 3D on every route, and a 0D flake on KPM, all ran. The 0D band route raises NotImplementedError, which is the intended behaviour.

Not done:
- The convergence order of the triangle integration in nk.
- A full scan in T and delta.
- The qtci route beyond the sparse/dense comparison.
- The excitonic SHG.
- The GPU paths.
- The metal labelling of the sparse window in the triangle integration, which qtci_optical_response.md already records as unmeasured; The agent only checked it on the grid.

No timing was taken on this machine. The three timing scripts were run once with AUDIT_SMALL set.
- `nonlinear-optics`: Read in full: conductivitytk/shg.py, nonlinearkernel.py, nonlineardc.py, nonlineardcfit.py, nonlineardrude.py and photocurrent.py. Read in shgsimplex.py: lines 1 to 500 (term catalogue, weights, divided differences, direct simplex kernel) and 995 to 1449 (shg_sources, _sum_sources, _fields, _prune, sigma_triangle, sigma_qtci). Not read in shgsimplex.py: lines 500 to 995 (the source build: _cluster_sources, _split_sources, _table_sources, _quick_sum, _binned, _row_sources) and 1133 to 1240 (_evaluate_sources_jit). The device (jax) path of nonlinearkernel was read only and not run. Followed into: kubo.py (_setup, _cell_factors, flat_axes, nonflat_components, _bond_vectors, _hopping_arrays, _bloch_phases, _kmesh, _fermi), htk/eigenvectors.py (hk_matrix_batch, parallel_diagonalization), the public wrappers in conductivity.py, and chitk/localspinchi.is_spin_degenerate. Checks run, all passed to rounding, so none is a finding. (1) A 2x2 supercell against the primitive cell on equivalent meshes (nk=12 against 24) of a strained Haldane metal: dc terms at second and third order, BCD, SHG grid, injection and rectified total agree to 1e-14. (2) Spinful against twice spinless: every routine to 2e-14, the triangle to 8e-13, the dc spin channel exactly 0 and the up channel exactly the spinless value. (3) Sparse and turn_spinful inputs give the dense result for every public routine, the 1D routines run, and the length gauge refuses degenerate spectra. (4) Source kernel against the direct simplex sum on a spinful strained Kane-Mele insulator and metal and on a spinful Rashba chain: 1e-14 to 6e-13. (5) The triangle converges to the grid on the spinful Kane-Mele metal (3.6e-2 at nk=24, 1.0e-2 at 48). (6) Time-reversal partner (every hopping conjugated): second-order Drude and the three qmd pieces flip sign, BCD and both third-order terms do not, and eta' = -conj(eta), all to 1e-14. (7) Nonlinear Drude: the Fermi-sea form, a finite-difference third derivative of the bands, and the Fermi-surface form of nonlineardc agree to 1.5e-6 at nk=192. Their 3e-4 spread at nk=48 is aliasing on a fixture whose smallest gap is 0.075. Inversion, the bc symmetry and the BCD Fermi-sea forms are covered by the existing tests and were not repeated. Seen and not pursued: _kbatch=64 in shg._sigma2_grid, _sigma2_length_grid and shgsimplex._fields was not timed. The qtci path prunes terms and fields on its 32x32 coarse scan, which could drop the transitions of a Fermi pocket smaller than the scan; this was not tested. A 1D chain whose lattice vector is off x is not a valid input (sculpt.rotate refuses it), so the index-against-dimensionality shortcut of nonlineardrude is not a finding. The frequency-row pool and the BLAS threads of the general kernel are already open in nonlinear_response.md.
- `bse`: Read in full: spinflip.py, pairbasis.py, kernel.py, interaction.py, solve.py, spectral.py, realspace.py, factorize.py, convolution.py, thermalhall.py, chebyshev.py, bands.py. Read in part: oracle.py from line 40, gauge.py from line 80, iterative.py from line 90, screening.py lines 1 to 135 and 170 to 660, topology.py lines 190 to 600, qtt.py lines 120 to 450. Not reached: qtt.py from line 450 on (MPO assembly and DMRG), the module docstrings at the heads of topology.py, gauge.py, iterative.py and oracle.py, and screening.py lines 135 to 170. Checks that agreed with an independent oracle: the full BSE at every Q of the mesh against the spectrum of the real-space TDHF operator of the folded supercell, on a spinful ionic chain with U=2, V1=0.6 at nk=4 (64 modes, 5e-14) and on the Neel honeycomb with U=3, V1=0.3 at nk=2x2 (62 modes besides the defective Goldstone pair, 3e-14); the spin-flip channel "all" against the BSE class at Q=(0.13,0.27) and (0.5,0) (1e-14); a 12-site 0D Lieb flake ferrimagnet with U=3, V1=0.4, real-space TDHF against channel "all" (8e-14) and Goldstone residuals 1.4e-13 in both spin-flip channels; the 2D Lieb ferrimagnet with U=3, V1=0.4 at nk=4, Goldstone residual 7e-13 in the acoustic and exchange channels, channel "both" a subset of "all" at Q on and off the mesh, weights of magnon_spectrum summing to 1; Tamm-Dancoff against full BSE at weak coupling (1e-4); the exciton density of states integrating to nv*nc (0.9987, the Lorentzian tails) with the dense and Chebyshev routes equal; the structure-factor integral 0.14921 against |D|^2/N = 0.14940 and its first moment 0.33571 against <D|A|D>/N = 0.33562. Not run: the analytic contact-interaction limit of the exciton, the absorption sum rule (the excitonic optics live outside bsetk; the structure-factor and density-of-states sum rules were checked in its place), the qtt solver (needs dmrgpy), the screened routes beyond the shape refusal, the thermal Hall and Chern numbers, and the accuracy of the iterative solver. No timing was taken on this machine; the two timing scripts were checked once with AUDIT_SMALL.
- `chi`: Read in full: chi.py, chitk/chiAB.py, gridchi.py, spinchi.py, pairchi.py, rpa.py, densitychi.py, localspinchi.py, kpmchi.py, static.py, magneticresponse.py, epsilon.py, pmchi.py, pmrkky.py, qpi.py. Skimmed to follow calls: simplexchi.py (MeshEigen, mesh_shift, _sandwich, _nonzero_rows), temperaturetk/defaults.py and occupations.py, rotate_spin.py, integration.py, geometrytk/bloch.py, the spinon and kondotk entry points of localspinchi. Not reached: the body of kernelchern.py (header only), qpitk.

Checks that passed. The grid kernel agrees with a brute-force Lehmann sum to 1e-14 at q on and off the mesh, in the matrix, diagonal and trace modes, with pAs, with ij_mode='accelerated', for a sparse Hamiltonian, in 3D and with nk as a list. The static chi_ij(q=0,w=0) equals dn_i/dV_j by finite difference to all printed digits. Spin rotation holds on a paramagnet (chi_xx=chi_yy=chi_zz to 3e-17, no cross terms). The dressed response of a Hubbard ferromagnet is covariant under a global rotation, and the ladder chi+- equals its combination of the full one. The Goldstone residual is the same before and after rotating the ferromagnet. On a Hubbard antiferromagnet on a two-site chain in a transverse field (a canted state), the site and pair kernels both give a smallest singular value of 1.1e-6 and 1.5e-6 at delta 1e-3 and 1e-4, a floor set by the SCF and not a delta scaling. The site and pair routes agree to 7e-15 at q and 4e-14 for the local response on a Hubbard antiferromagnet. On a saturated Hubbard ferromagnet the 'rpa' and 'pair' magnon routes give the same acoustic magnon (1.8392 at q=1/3). localspinchi agrees with chiAB to 1e-16 on its degenerate, collinear z, collinear along a tilted axis and spinful routes. Mermin is exact in the static limit and conserves the total charge at q=0. Kramers-Kronig holds for the Lorentzian and Mermin responses to the quadrature: the residual doubled from dw=0.01 to 0.02 and did not change from a window of 40 to 160.

Not covered or not decisive. The pair route with a genuine inter-site interaction (J1 or V1) was run only on weakly polarized states (moment 0.025, the same for both interactions, likely an open shell at nk=16), so it is not covered on a solid ferromagnet or a canted state. KPM against chiAB_q was compared only on a metal at nk=8, where the line shapes differ, which cannot decide. Not reported, by design or documentation: channel= on the site route of get_magnon_bands raises TypeError, which the docstring limits to the pair route; the larger-gamma extra poles of the site route; the charge RPA keeps T=delta. Not checked: chargechi_reciprocal, the QPI paths, the static correlators beyond reading, the RKKY routines, kernelchern.
- `topology`: Read in full: src/pyqula/topology.py and every file of src/pyqula/topologytk/ (berry, occstates, overlap, qgt, bott, symmetryeigenvalues, green, operatorberry, topologicalsector, wannier, realspace, kpmchern, plaquette, nestedwilson, anomaloushall, orbitalmagnetization, thermalhall, pfaffian, greenwinding, multipolechiral). To follow calls the agent also read densitymatrix.occupied_projector, htk/eigenvectors (hk_matrix_batch, peigh_bloch), klist.infer_kmesh_density and infer_kmesh_dk, the topology delegators and get_gk_gen of hamiltonians.py, geometrytk/bloch and fractional, bandstructure.berry_bands and operators.get_berry.

What the agent ran, all small. Haldane (t2=0.1, mass 0.2 and 0.6, normal and with a1 and a2 exchanged): grid, Wannier winding, QGT Chern in both gauges, the map (reciprocal and reduced, a rotated lattice, nsuper=2), the anomalous Hall conductivity, the Bott index on 6x6 and 5x4 supercells and chern_mod_3. All agree, and all flip under the exchange except the Cartesian AHC, which is documented. QWZ at m=-5, -1, 1, 5: grid, Wannier and chern_mod_4 agree. Kane-Mele with and without Rashba, with a trivial mass, and exchanged: z2 Wannier, parity Z2, spin Chern, the sz-weighted Chern (operator_berry and Green), spin Bott and mirror Chern agree. Spinful Haldane with no exchange gives C=2 by eight routes. At the transition (m=4.5 t2) grid and Wannier return 0 with no warning, while Bott, chern_mod_n and the QGT raise. In a metal the Bott index returns 1, which the record of 29 November 2026 decides. The AHC in a strained Haldane metal agrees with an independent Fermi-sea sum of the atomic-gauge QGT curvature to 1e-15.

Not run: greenwinding, nestedwilson, multipolechiral, thermalhall, orbitalmagnetization, the real-space markers (dense and KPM), the 1D invariants (winding, DIII Z2, Berry phase), the 3D invariants, precise_chern, chern_qtci and any Nambu case. The agent checked the QGT against the Wilson plaquette (lattice gauge) and the AHC Kubo sum (atomic gauge), not against a finite difference of the projector. The agent checked the Bott index on supercells of up to 72 sites, not on a large flake.

Seen and not written up. A Wilson-mode get_berry_curvature on a 3D Hamiltonian raises NotImplementedError while its docstring describes the 3D map, a stale docstring. split_chern diagonalizes the mesh four times: operator_gap, _check_insulator, and _sector_chern for sign=+1 and -1 separately; the first two are in bug_audit_9 #5. nestedwilson._occupied_grid and _min_direct_gap loop over the k-points with serial eigh. operator_berry rebuilds the multicell copy and the generator at each k (topology.spin_chern). By mistake the agent started one stray python3 with empty input outside the wrapper; it ran nothing.
- `wannier`: Read in full: src/pyqula/wanniertk/wannierize.py (all 1715 lines, including lines 1 to 800 that no sweep had read), wannierhamiltonian.py, src/pyqula/wannier.py, and from wannierpy: __init__.py, _worker.py, api.py, _engine/__init__.py, overlap.py, ws_vectors.py, wannierise.py, kmesh.py, disentangle.py, params.py. The agent only listed the functions of io_helpers.py (The agent read reciprocal_lattice), _engine/projections.py and _engine/sitesym.py. They cannot be reached from get_wannier_hamiltonian, which passes sym=None and no projections, so the agent did not review them. Checks that came out fine, so they are not findings. The full manifold reproduces h off the mesh: gapped honeycomb 1e-10, 3D diamond_lattice_minimal at nk=4 2e-14, spinful chain with Rashba and exchange 5e-12, Nambu chain with s-wave, Rashba and exchange 2e-15. A Hamiltonian already in a localized basis returns itself for a partial selection (spinful chain with exchange 3 along z, bands=[0,0], off-mesh error 9e-16 and spread 0; spinful honeycomb with exchange 5, bands=[0,1], 1e-10). Frozen states are exact on the mesh (1e-14 for graphene, and for kagome with dis_win_max=1.5 cutting the top band, which checks the per-k window bookkeeping). The frozen-window off-mesh error falls with nk from 8 to 12, both as is and with wannier-1 fixed. The 3D partial error falls from 2.4e-2 to 4.9e-3 between nk=4 and 6. The spread decreases monotonically in the conjugate gradient on gapped groups: honeycomb valence band at nk=8, and the 2x2 honeycomb valence manifold at nk=6 and 9, with largest one-step increase 6e-7. On kagome bands=[0,1] the spread jumped from 5.9 to 40, but that group touches band 2 at K, which is on the mesh, and upstream Wannier90 also accepts a line-search step without checking that the spread went down, so the agent does not report it. The default cutoff=1e-6 did not change any cell. The conjugated Gram matrix of the SCDM pivoting gives the same pivots. Not covered: symmetries= and the electron-hole post-processing were read but not run beyond one full-manifold Nambu case, and auto_split_clusters was read but not run. As optimizations the agent also saw the mesh diagonalized twice (_default_trial_vectors and _build_overlaps, plus again per cluster), the O(num_kpts^2) loop of _mesh_index_of, and the uncached one-pass-per-cell parsing in wannier.read_multicell_hamiltonian. The agent judged these lower and did not time them. After the read-out of a .win file, wannier_disentanglement_window holds the raw keyword values and not the resolved windows; The agent left that out as a diagnostic.
- `kpm-dos-ldos`: The agent read these files in full: dos.py, kpm.py, ldos.py, kpmtk/densitymatrix_kpm.py, kpmnumba.py, pairmomentsnumba.py, ldosmap.py, truncation.py, ldos.py, momenttoprofile.py, kernels.py, bandwidth.py, density.py, scaleguard.py, dostk/simplexdos.py, adaptivedos.py, eigtodos.py, and every file of ldostk/. To follow calls the agent read parts of spectrum.total_energy, green.green_operator(_batch), bandstructure.get_bands_nd, htk/matrixcomponent.full2profile, densitymatrix.restricted_dm, kpointstk/kmesh.py and paralleltk/multiprocess.py (the seeding of the process pool).

The agent ran these checks against oracles, and they came out clean:
- DOS normalization, total and below the gap, with and without a projector, in ED grid, triangle, qtci, KPM and Green.
- The LDOS summed over sites against the DOS, for arpack, green and triangle, spinless, spinful and Nambu.
- The KPM LDOS map (get_multildos and get_ldos in mode KPM) against the exact Jackson profile from eigh: a 0D spinful complex flake, a 2D periodic cell and a Nambu cell, with sz and sx operators. All agree to 1e-15.
- The light-cone truncation against full=True: identical.
- The stochastic KPM DOS converges to the exact trace (3e-3 at 6000 tries), and the projected KPM DOS too.
- The 3D tetrahedron count against a dense mesh, and the 1D segment DOS against the analytic chain DOS (first-order error, as documented).
- The sz-weighted DOS up to E_F against the occupied sz expectation value.
- The KPM Fermi count (get_fermi4filling_kpm) for gapped, metallic and half-filled-level cases, fillings 0 and 1, T=0.05, and Nambu with zero pairing. The trace of get_dm_kpm on the shifted h equals the filling to 1e-10. The Nambu level differs by 8e-4 because it is not refined, which is documented.

The agent also checked behaviours that turned out to be documented conventions, not bugs: the flat simplices dropped by the triangle DOS, and the missing 1/pi of the surface routines.

The agent read but did not run: correlator0d, dm_ij_energy, dm_vivj_energy, edge_dos, kpm.total_energy and factored_dos in kpm.py; atomicmultildos, ldosr and sparseldos; the adaptive mode; dos_surface, bulkandsurface and surface2bulk; ldosmap in grid mode and spatial_energy_profile; the sparse num_bands branch of multildos; dos0d, dos0d_kpm, dos0d_sites, dos1d_sites, dos3d and calculate_dos_hkgen. The agent did not reach kpmjax.py and pairmomentsjax.py (excluded) or any GPU path.

Two observations outside its area, read only and not run:
- spectrum.total_energy(mode="integrate") integrates enek over [-1,1] in 1D (and [-1,1]^2 in 2D) without dividing by the length (area), so it looks 2x (4x) too large.
- integration.peak_integrate returns i1+i2+i2, a sum of quad tuples, instead of i0+i1+i2.
- `green-embedding-transport`: The agent read these files in full: embedding.py, embeddingtk/embedded.py, boundaryembedding.py, selfenergies.py, ldos.py, didv.py, ingap.py and kappa.py; green.py, dyson.py, greentk/selfenergy.py, rg.py, kchain.py, dyson.py and supercell.py; heterostructures.py; transporttk/smatrix.py, slicing.py, selfenergy.py, builder.py, didv.py, thermaldidv.py, central.py, dos.py, ldos.py, fullgreen.py, localprobe.py, landauer.py, unitarize.py, fermidirac.py, sdos.py and kdos.py. The agent read htk/kchain.py, htk/green.py, integration.complex128contour and bloch_phases only to follow calls. transporttk/kappa.py and kappa_jax.py were excluded and not read.

These checks ran and came out right, so they are not findings. The clean chain conductance is an integer, spinless and spinful, with no central region, two cells or a sliced sparse supercell. The raw S-matrix is unitary to about 60 delta, as recorded. The 1D embedding matches a 801-site finite chain to 1e-9, at nsuper=1 and 3. The 2D adaptive local G and the nsuper=2 blocks match a 600x600 k-sum to 1e-4. The NNN and third-neighbour decimations match a k-sum and a finite chain. A 2D square junction gives the open-channel fraction. The LocalProbe DOS matches -Im G/pi. The batched selfenergies match the scalar ones. Sparse supercell embeddings match dense ones. The bulk Green's function of rg passes its two-sided Dyson check. The refusal at E=0 on a lead with intra=0 is a real surface state, by design.

Not run: Keldysh, kappa, finite-temperature dI/dV, the 3D tetrahedra, a 2D defect against a large supercell, the 1D-to-2D junction branch of build, and the non-Hermitian leads. Records: The agent read long_scattering_regions.md in full and parts of open_items.md, bug_audit_5.md, bug_audit_6.md, bug_audit_9.md, bug_audit_10.md, bug_audit_2.md and sancho_rubio_decimation.md. The agent only grepped kondo_tunneling.md, orbital_field_in_a_superconductor.md, bug_audit_7.md and qtci_dos_green.md. Also, one empty python3 process was started outside the wrapper by mistake during a sed step. It ran no code.
- `operators-spectra`: Read in full: operators.py, operatortk/registry.py, degenerate.py, spin.py, valley.py, inplane_valley.py, angularmomenta.py and sharpen.py. Also read in full: bandstructure.py, spectrum.py, kdos.py, unfolding.py, fermisurfacetk/singlefs.py, fermisurfacetk/spinsplitting.py, klist.py, every file of kpointstk/, symmetry.py and symmetrytk/localsymmetry.py. symmetrytk/pointgroup.py was read from line 200 to the end only; audit 11 read lines 1 to 230. fermisurfacetk/swarmfs.py was never opened. operatorlist.py does not exist.

The agent followed calls into algebra.eigh, eigvalsh and smalleig, htk/eigenvectors.py (get_eigenvectors and the batched Bloch helpers), current.current_operator and derivative, topologytk/green.py (berry_operator and both generators), increase_hilbert.get_spinless2full, geometry (reciprocal vectors, k2K), filling.eigenvalues, and the Hamiltonian methods get_vev, get_single_vev and get_operator.

These checks ran and came out right. The K and K' labels give E=0 on the honeycomb lattice with a1,a2 at 120 and at 60 degrees, and the default path does too. The unfolded bands of a 2x2 and of a [[2,1],[0,1]] honeycomb supercell, with Rashba and exchange, match the primitive bands within 3.6e-15, with weight Nrep on each matching state and weights summing to N. The Fermi-surface weight of the triangular lattice is C6 symmetric in the mesh coordinates within 4e-14 on both bases. This was a symmetry check of the k-mapping, not a band-crossing count. The random mode of total_energy is within statistics of the mesh. The Berry operator agrees between dense and sparse within 0.3%, the difference of the two finite-difference steps. An apparent agreement of yposition with lambda r: r[1] on a Nambu ribbon was 0 against 0 on a symmetric ribbon, so it is not evidence either way; finding 1 rests on the layer test.

Not run: the green and KPM modes of the kdos with an operator, write_surface*, surface_kdos, interface, lowest_bands, berry_bands, ev2d, and whether _eigen_batched should apply a matrix operator to the whole batch rather than one kpoint at a time.

All runs went through the wrapper, except one slip: a shell command started python3 with empty input, which executed nothing. The timing scripts were checked once with AUDIT_SMALL, and no timing is quoted.
- `geometry-builders`: Read in full: geometry.py, geometrytk/lattices.py, geometrytk/bloch.py, fractional.py, galgebra.py, replicas.py, strain.py, sublattice.py, neighbor.py, specialhopping.py, peierls.py, kanemele.py, kekule.py, multilayers.py, specialgeometry.py, sculpt.py, specialhamiltonian.py, rotate_spin.py, magnetism.py, specialhamiltoniantk/altermagnets.py, heavyfermion.py, highorderTI.py, TI.py, tmdc.py, topologicalheavyfermion.py, decorated.py, threebandtmdc.py, xwave.py, graphenetk/geometry.py, hamiltonian.py, elastic.py. Read to follow calls: htk/g2h.py, the parametric builders of multicell.py, Hamiltonian.add_kekule and add_hopping_matrix. Skimmed: graphenetk/gsfe.py (first 80 lines only). Not reached: graphenetk/relax.py, the end of gsfe.py, geometrytk/amorphous.py, fractals.py, readgeometry.py, write.py. Checks that passed: first-neighbor coordination of 23 lattice factories and 9 ribbons; neighbor_distances of the honeycomb, triangular, square and kagome lattices and of honeycomb_lattice(7); add_peierls(1/3) against add_periodic_peierls(1) on the square (1,3) cell (sorted spectra agree to 1e-16) and against the Harper bands of flux 1/3 (band edges agree to 1e-4); the flux sign of add_peierls against add_periodic_peierls on a Haldane honeycomb cell with 3/4 flux per hexagon (agree for the same sign, 0.56 apart for the opposite sign); the Kane-Mele gap of 9 lambda (the Haldane convention) on honeycomb_lattice(1), (3), (4), (7); twisted_bilayer(m0) for m0=1,2,3 (site count 4(3m0^2+3m0+1), three in-layer neighbors at distance 1 for every site, images included); the AB, ABC and AA multilayer_graphene spectra at K; compute_magnetization signs. Optimizations 8 to 10 each have a timing script, checked once with AUDIT_SMALL through the wrapper (maxdiff 0 in all three).
- `leaves`: Read in full: spinwavestk/lsw.py, spinwavestk/topology.py, spinwaves.py, qpitk/fourier.py, impurity.py, ldosmap.py, realspace.py, tmatrix.py, temperaturetk/occupations.py, convolution.py, defaults.py, interpolatetk/* (3), potentialtk/* (2), potentials.py, classicalspin.py, classicalspintk/localenergy.py and align.py, latticeising.py, latticegas.py, statphystk/correlator.py, entanglement.py, entanglementtk/* (3), energeticstk/alloytk.py, nonhermitiantk/* (7), gap.py, filling.py. Followed calls into geometry reciprocal vectors, lattices builders, htk/matrixcomponent.full2profile, ldos.py sector handling, bsetk/solve.solve_pseudo_hermitian, densitymatrix.full_dm, chitk/qpi.get_qpi. Checks run and found fine (not reported): linear spin waves of the honeycomb ferrimagnet S_A=1, S_B=0.5 with XXZ exchange against the closed form (1e-15); triangular ferromagnet with J1=-1, J2=0.2 in a field, primitive cell folded against the 2x2 supercell (2e-15) and by hand at two q; classical minimizer on the triangular 3x3 and square 2x2 antiferromagnets (-3 and -4 per spin); Ising flip energy change against the energy difference (1e-14); Ising single-flip, Kawasaki, gas swap and gas grand-canonical Monte Carlo against exact enumeration on 9 sites at T=1.7 and 6 (agree at T=6 and for the canonical chains; at T=1.7 the single-flip chain is limited by tunnelling between the two magnetized sectors, so that run does not resolve a bias of a few percent); local energies summing to the total; entanglement entropy of a dimer (ln 2) and of a dimerized ring against the correlation-matrix formula by hand; set_filling with a per-site array on a spinful 2-site chain; set_filling(0.3) on a 12-state island giving get_filling 0.3 at T=0 and T=0.05; get_gap of a metal (dense and sparse 0). Read but not run: the thermal Hall and Chern routines of spinwavestk/topology.py, nonhermitiantk (band structure, biorthogonal DOS), the 2D and BdG entanglement paths, temperaturetk/convolution.py, build_occupations beyond the island check, statphystk structure factor, the utility functions of potentials.py. Optimizations considered and not reported: the per-q loop of SpinWaveMesh (small absolute cost for small cells), loop_occupations rediagonalizing the mesh on every full_dm call (deliberate design, caching risky).
- `backends`: Read in full: gpu.py, parallel.py, paralleltk/multiprocess.py, clustercommon.py, localbackend.py, slurmbackend.py, limits.py, integration.py, qtcitk/densitymatrix_qtci.py, gkintegrate.py, meshfields.py, selfenergy_qtci.py, aaatk/aaa.py, selfenergy_aaa.py, algebratk/chebfilterjax.py, bsetk/chebyshevjax.py, bsetk/screeningjax.py, chitk/chijax.py, chitk/pairchijax.py, dmtk/fulldmjax.py, htk/eigenvectorsjax.py, kpmtk/kpmjax.py. Read in part: kpmtk/pairmomentsjax.py lines 1 to 140 (not 140 to 394); scftk/densitydensity_jax.py lines 1 to 400 and 900 to 1270 (not 400 to 900, the Newton, Levenberg-Marquardt and fsolve solvers); scftk/vjinteraction_jax.py lines 160 to 613 (not the module docstring, 1 to 160). Followed calls into htk/eigenvectors.py, htk/bloch.py, densitymatrix.py, kpmtk/kpmnumba.py, chitk/chiAB.py, chitk/pairchi.py, scftk/densitydensity.py, greentk/rg.py, greentk/selfenergy.py, transporttk/localprobe.py, keldyshtk/current.py (build_selfenergy_aaa), dos.py (autodos).

Run and clean (not findings): the batched eigh and the fused Bloch eigh of the device route against numba on a spinful honeycomb with Rashba, exchange and Haldane terms (2e-15, eigenvectors diagonalize the host H(k) to 4e-15; single precision eigenvalues 2.3e-6); full_dm_accumulate device route against numba with four directions (1.1e-16); KPM moments jax against numba, real, complex, batched and operator-weighted (1e-14) and against the exact recursion; chiAB_q device against CPU in double on a 2D Rashba-exchange metal at a generic q and q=0, T=0 and T=0.05 (3e-15); x64 is on after import; SelfenergyAAA validation_error against the true error on 40001 points for an s-wave chain lead in three windows (3.3e-4 against 3.6e-4, 3.9e-4 against 3.8e-4, 2.8e-4 against 2.9e-4, all converged honestly) and the bare aaa errvec against its true error (3.76e-10 against 3.78e-10); bloch_selfenergy mode=\"full_adaptive\" in 1D and 2D honours error and matches the exact chain and a fine square mesh (1e-8, 1.7e-7); pcall with a pool of 2 against the serial loop with seeded randomness (identical). Checked and dropped: the jax mean-field step at a held filling calls eigvalsh and then eigh on the same H(k), but the compiled program has a single zheevd call, so XLA already merges them.

Read but not run: screeningjax, chebyshevjax, chebfilterjax, pairmomentsjax, the qtcitk modules, the two jax SCF engines beyond the step core, the slurm and local backends. Seen and not reported for lack of a timing script that a CPU node can measure: the device routes of chiAB_q and pair_chi0 build H(k) and H(k+q) point by point in Python, pair_chi0 adds nk times npair bloch_phase calls (also on its CPU path, outside this area), and both diagonalize the whole mesh twice even for q on the mesh. Thread safety beyond greentk/rg.py's _batch_lock was not checked in general; the only Python threads in the package are the two AAA lead builds, and for a Heterostructure both reach only the locked kernel. The slurm backend carries a hard-coded node exclusion list of one specific cluster, not verified against Slurm and not reported.

## Verifier summaries

- correlated-and-core: All 14 findings of the group are confirmed; none is refuted and none is already in future_development. The agent lowered one severity: kondo-anderson-2 is a documented default (docstring, guide and test helper), so it is a missed case of the inherit rule of 1 December and not a silent error. The agent added a warm-up call to three timing scripts (core-hamiltonian-5, core-hamiltonian-3 and kondo-anderson-3), since the current path ran first and paid the lazy imports; the five scripts run with AUDIT_SMALL=1 through the wrapper. No timing was taken.

Related points the agent saw while verifying:
- scf-core-3: line 245 is the equation of arXiv:0801.3098 as printed (u_n = -sigma (I - Y A) g with H_0 = sigma I). The same paper's Newton step makes H approximate (J - I)^-1, which is negative for a contraction, and its Pratt step is +lambda g. So the sign is inherited from the text, and the repair leaves the literal algorithm box.
- kondo-anderson-1: the 2D square lattice (U=4, V=1, nk=8, T=0.05, delta=0.02) passes the 1e-3 test only at 128 to 256, the last doubling the cap allows, so 2D is one doubling away from the same raise. A larger cap does not repair 3D: with the nk^-2 law the first doubling below 1e-3 is 64 to 128, 2.1e6 points.
- core-hamiltonian-7: the product raises in both orders (h1*h2 and h2*h1).
- core-hamiltonian-2: the RPA screening path does check the shape of the inherited V and raises; only the bare path is silent.
- kondo-anderson-2: the sibling kondotk/spinonchi.py reads h.temperature directly, not through temperaturetk.defaults.mean_field_temperature as the finder wrote.
- scf-core-1: densitydensity_jax.py takes the same flags; its energy tail was not checked by the finder or by me.
- optics: All ten findings of the group are confirmed, none refuted and none already recorded. The agent reproduced each one with its own model and its own oracle, and the seven timing scripts run with AUDIT_SMALL=1 through the wrapper (exit 0 each, small branch confirmed from the printed sizes). The agent edited none of them and took no timing.

Bugs: bse-1 (an undersized V is silently put on the first spin-orbitals, off by 0.17 on its case), bse-2 (csr h.V of the sparse KPM engine crashes every bsetk consumer; the dense oracle gives the same magnons to the KPM floor once V is dense), nonlinear-optics-3 (no byte guard on the weights of the triangle SHG, 10.4 GB at 24 bands and nk=64, not run at that size).

Optimizations: linear-optics-1, -2, -3, nonlinear-optics-1, -2, bse-3, bse-4, each with the same numbers to rounding on tensors whose size the agent printed.

Corrections to the suggested fixes. In nonlinear-optics-3 the occupation prune saves about half at best with many bands and almost nothing for a metal, so the byte guard is the repair. In nonlinear-optics-2 the gate turns the refusal of gauge='length' on a spin-degenerate spinful cell into a result, which is the maintainer's choice. In nonlinear-optics-1 and bse-4 the prototypes do not cover the third-order kernel and the exciton routes; The agent checked the third-order kernel with its own multiplet sum (1e-13 on 579). In linear-optics-2 the timing script covers the optical route only; The agent checked the Bastin route myself (4.3e-15 on 0.586).

Not done by me: the triangle SHG of nonlinear-optics-2 (compile time against the 150 s cap), the 24-band allocation, and mode_chern and spectral._qpath_map of bse-4, confirmed by reading only.

Related things seen while verifying. In bse-1 a 3x3 matrix and a plain 2x2 matrix also run silently on a 4-orbital cell. The default spinful get_hamiltonian() of a model with no magnetism cannot use gauge='length' of the SHG at all today, since every band is a degenerate pair. realspace._fold turns a sparse interaction dense per lattice vector before making it csr again.
- responses-and-topology: The agent confirm 19 of the 20 findings and return one as known. All twelve bugs reproduce against its own oracles: closed-form BCS in plain numpy for chi-1 and chi-2, its own Fukui-Hatsugai-Suzuki and Kubo sums for the topology group, and the exact orbital limit of a full manifold for the Wannier centres. topology-4 is known: notebook_physics_review.md, "What is still open", already lists that get_berry_curvature returns the lattice-gauge curvature; the decision of the default and the docstrings are still missing. For wannier-1 the verifier lowers the severity, since the engine warns and the fixed point is the same.

The eight timing scripts (chi_5, chi_6, topology_1, topology_2, topology_3, wannier_1, wannier_5, wannier_6) run with AUDIT_SMALL=1 through the wrapper with exit 0, and each prototype gives the numbers of the shipped route. The agent took no timing. The agent edited two of them in place:
- chi_5.py: a warm-up of both routes before the clock, since the first call loaded the numba kernels inside the time of the current route only.
- wannier_1.py: the label "converged as is" corrected, since the 5000-iteration run stops at the cap at the small size.

Related defects seen while verifying:
- The sparse branch of topologytk.green.berry_operator has the same opposite sign and a fixed dk=1e-4, so the dense and the sparse Berry operator disagree where the curvature is small: +0.00255 against -0.00516 at k=(0.31,0.17), delta=0.1, on the Haldane model.
- get_chi of a superconductor is also wrong at finite q: -0.591 against the BCS value -0.369 at q=0.17 on the chain of chi-1.
- Graphene with one Wannier function at nk=6 does not converge within 8000 disentanglement iterations as the code is, and takes 90 with the self-neighbour weight removed.
- The prototype of chi-5 leaves out the loop occupations (ref.energies) and eigen, which the repair must keep.
- berry_green_rmap_kpoint prints a line per evaluation with integral=True.

Not covered: the RPA dressing of the Nambu spin response with the proposed factor 1/2, the padding-length dependence of wannier-1, wannier-6 on a padded 1D or 2D mesh, and the chi-5 and topology prototypes at full size.

One departure from the run rule: by mistake the agent ran `python3 --version` once outside the wrapper. It printed a version and ran no calculation.
- spectral-green-operators: All 25 findings of the group are confirmed, none refuted and none already recorded. The agent reproduced the 13 bugs with its own oracles (analytic surface Green's function, analytic bound-state weight, the BTK limit, the BCS occupation, sum rules of projectors, its own Jackson kernel). The 12 timing scripts run through the wrapper with AUDIT_SMALL=1 and their two paths agree. The agent changed none of them and took no timing.

Three severities are lower than the finder's or need a decision. kpm-dos-ldos-7 is an error of order 1/npol, minor, and the docstring sentence that calls the grid cut consistent with get_fermi4filling_kpm is stale. operators-spectra-5 is a legacy route with one example caller. green-embedding-transport-3 is a normalization choice of the maintainer: the surface family was documented without the 1/pi, spin_splitting_density was divided.

Fix notes that change a suggested repair: the deterministic test of autodos has to read the mode (kpm-dos-ldos-2), the KPM DOS has random k-points by default (kpm-dos-ldos-1), require_spin_blocks has its own tolerance and message (operators-spectra-8), and the contour shortcut needs a Hermitian m (green-embedding-transport-5).

Related defects seen while verifying, not among the 25:
- integration.peak_integrate returns i1+i2+i2, a concatenation of three quad tuples, and has no caller in src (by reading).
- get_kappa of an Embedding built with nsuper also returns one site, the same defect as green-embedding-transport-4.
- A weak s-wave lead (pairing 2e-5) next to a superconducting lead is taken as normal by the absolute threshold of get_reflection_normal_lead, and didv returns a number with no error.
- "zposition" and lambda r: r[2] differ in sign on the holes of a Nambu Hamiltonian, part of operators-spectra-1.
- The guide says dos.surface_dos returns the surface and bulk densities of states, and the code returns only the energies and the surface one (by reading).


- builders-leaves-backends: The agent verified all 26 findings of the group, each with its own run, and confirmed every one of them. None is in a record older than this sweep. The only record that mentions them is bug_audit_12.md, the record of this sweep, which lists them as unverified, so none of them is "known". The checkout is 04574753, and `git diff --stat f0786e4b HEAD -- src tests` is empty, so the code is the code of f0786e4b. backends-2 is the same defect as chi-3 of this sweep, imode="adaptive".

The agent ran the seven timing scripts once each with AUDIT_SMALL=1 through the wrapper, and every one runs. maxdiff is 0 in six and 1.3e-14 in leaves-1. The agent took no timing on this machine. The agent corrected the three geometry-builders scripts in place: each now makes one warm-up call before t0. Without it, about 1.35 s of first-call cost went into "current" at the small size: 1.369 s before and 0.014 s after for builders-8, 1.346 s and 0.007 s for builders-10. Numbers taken with the old scripts overstate the speedup at small and medium sizes.

The agent noticed three related defects while verifying.
- In multilayers.build_honeycomb_trilayer the intracell term `ho.intra += add_interlayer(t,go.r,go.r)` also lacks has_spin, not only the intercell one, so the spinless ABC trilayer fails already at the intracell matrix.
- potentials.commensurate_potential normalizes a12 by |a1| twice and never by |a2|. For a cell with |a1| != |a2| that is not orthogonal, the choice n=6, 4 or 3 can be wrong. The agent saw this by reading and did not run it.
- In backends-7 the function the SCF loop calls on every iteration is densitymatrix.full_dm_accumulate_sparse_with_fermi, reached through dm_and_fermi in scftk.densitydensity.densitydensity. _get_dm_ed is reached only once, so the location and the fix of that finding point at the wrong function.


## Timings

Seconds on one cluster node at 4 numba threads and one BLAS thread, at the size each script
calls realistic. "Ratio" is current over proposed; "max difference" is the largest difference
between the two results. Two cases need a word. The proposed path of `kpm-dos-ldos_4.py` is
slower, and those of `kpm-dos-ldos_1.py` and `kpm-dos-ldos_4.py` differ from the current path by
2e-2, so they change the numbers and are not the same computation made faster. The two scripts
of the linear optics hit the cap of 180 s and gave no number.

| script | label | current | proposed | ratio | max difference |
|---|---|---|---|---|---|
| `bse_3.py` | bse-3 | 27.3789 | 11.5382 | 2.4 | 9.148e-14 |
| `bse_4.py` | bse-4 | 2.3798 | 2.0381 | 1.2 | 0.000e+00 |
| `chi_1.py` | chi-opt-1 | 3.5785 | 0.3918 | 9.1 | 7.694e-15 |
| `chi_2.py` | chi-opt-2 | 4.5790 | 0.5638 | 8.1 | 0.000e+00 |
| `core-hamiltonian_1.py` (corrected, see the second table) | core-hamiltonian-5 | 4.0027 | 0.2245 | 17.8 | 0.000e+00 |
| `core-hamiltonian_2.py` (corrected, see the second table) | core-hamiltonian-3 | 0.2198 | 0.0008 | 274.8 | 0.000e+00 |
| `core-hamiltonian_3.py` | core-hamiltonian-6 | 0.3337 | 0.0329 | 10.1 | 0.000e+00 |
| `green-embedding-transport_1.py` | green-embedding-transport-5 | 0.9097 | 0.4216 | 2.2 | 1.316e-16 |
| `green-embedding-transport_2.py` | green-embedding-transport-6 | 0.5310 | 0.2824 | 1.9 | 6.198e-15 |
| `green-embedding-transport_3.py` | green-embedding-transport-7 | 9.9582 | 1.9602 | 5.1 | 1.364e-12 |
| `kondo-anderson_1.py` (corrected, see the second table) | kondo-anderson-3 | 0.8230 | 0.1074 | 7.7 | 3.109e-14 |
| `kpm-dos-ldos_1.py` | kpm-dos-ldos-1 | 21.8117 | 11.5410 | 1.9 | 2.713e-02 |
| `kpm-dos-ldos_2.py` | kpm-dos-ldos-2 | 1.8645 | 0.6544 | 2.8 | 0.000e+00 |
| `kpm-dos-ldos_3.py` | kpm-dos-ldos-3 | 2.1457 | 1.3076 | 1.6 | 1.110e-16 |
| `kpm-dos-ldos_4.py` | kpm-dos-ldos-4 | 2.2453 | 6.0971 | 0.4 | 2.031e-02 |
| `kpm-dos-ldos_5.py` | kpm-dos-ldos-5 | 23.7214 | 0.1045 | 227.0 | 1.432e-14 |
| `linear-optics_1.py` | | timed out at 180 s, see the second table | | | |
| `linear-optics_2.py` | | timed out at 180 s, see the second table | | | |
| `linear-optics_3.py` (corrected, see the second table) | linear-optics-3 | 5.208 | 1.084 | 4.8 | 1.110e-16 |
| `nonlinear-optics_1.py` | nonlinear-optics-1 | 3.9548 | 1.8959 | 2.1 | 1.423e-14 |
| `nonlinear-optics_2.py` (corrected, see the second table) | nonlinear-optics-2 | 5.8026 | 1.8610 | 3.1 | 1.311e-12 |
| `operators-spectra_10.py` | operators-spectra-10 | 2.4580 | 0.0242 | 101.6 | 0 |
| `operators-spectra_7.py` | operators-spectra-7 | 17.5194 | 1.2159 | 14.4 | 2.887e-15 |
| `operators-spectra_8.py` | operators-spectra-8 | 1.4920 | 0.4086 | 3.7 | 1.776e-15 |
| `operators-spectra_9.py` | operators-spectra-9 | 0.8616 | 0.2043 | 4.2 | 3.053e-15 |
| `scf-core_4.py` (corrected, see the second table) | scf-core-4 | 0.019131 | 0.008726 | 2.2 | 2.776e-17 |
| `topology_1.py` | topology-opt-1 | 18.858 | 8.220 | 2.3 | 2.698e-14 |
| `topology_2.py` | topology-opt-2 | 29.513 | 0.338 | 87.3 | 2.194e-13 |
| `topology_3.py` (corrected, see the second table) | topology-opt-3 | 2.886 | 1.367 | 2.1 | 1.769e-13 |
| `wannier_1.py` (corrected, see the second table) | wannier-1 | 63.634 | 6.121 | 10.4 | 3.303e-08 |
| `wannier_5.py` | wannier-5 | 42.894 | 34.761 | 1.2 | 0.000e+00 |
| `wannier_6.py` | wannier-6 | 15.684 | 0.258 | 60.8 | 0.000e+00 |

### The second run

The scripts corrected after the first run, those written after it, and the two that hit the cap,
on one cluster node at 4 numba threads and one BLAS thread, against the source before the
repairs. The geometry builders give the largest gains: the hopping function called on every pair
of every cell (`geometry-builders-8`, 101 s to 0.9 s) and the dense spin rotation of a sparse
Hamiltonian (`geometry-builders-9`, 36 s to 4 ms), both with identical results.

| script | label | current | proposed | ratio | max difference |
|---|---|---|---|---|---|
| `backends_5.py` | backends-5 | 0.744414 | 0.240529 | 3.1 | 0.000e+00 |
| `backends_6.py` | backends-6 | 0.388915 | 0.272785 | 1.4 | 0.000e+00 |
| `chi_5.py` | chi-5 | 0.5869 | 0.4502 | 1.3 | 0.000e+00 |
| `chi_6.py` | chi-6 | 3.8164 | 0.3831 | 10.0 | 7.694e-15 |
| `core-hamiltonian_1.py` | core-hamiltonian-5 | 3.3106 | 0.2146 | 15.4 | 0.000e+00 |
| `core-hamiltonian_2.py` | core-hamiltonian-3 | 0.2157 | 0.0007 | 308.1 | 0.000e+00 |
| `geometry-builders_1.py` | geometry-builders-8 | 100.898 | 0.865 | 116.6 | 0.000e+00 |
| `geometry-builders_2.py` | geometry-builders-9 | 36.381 | 0.004 | 9095.2 | 0.000e+00 |
| `geometry-builders_3.py` | geometry-builders-10 | 4.478 | 0.190 | 23.6 | 0.000e+00 |
| `kondo-anderson_1.py` | kondo-anderson-3 | 0.7231 | 0.0999 | 7.2 | 3.109e-14 |
| `leaves_1.py` | leaves-1 | 0.5887 | 0.1087 | 5.4 | 3.997e-14 |
| `leaves_2.py` | leaves-2 | 7.2823 | 0.4663 | 15.6 | 0.000e+00 |
| `linear-optics_1.py` | linear-optics-1 | 262.318 | 14.729 | 17.8 | 5.587e-10 |
| `linear-optics_2.py` | linear-optics-2 | 188.232 | 73.848 | 2.5 | 3.662e-11 |
| `linear-optics_3.py` | linear-optics-3 | 15.207 | 1.699 | 9.0 | 1.110e-16 |
| `nonlinear-optics_2.py` | nonlinear-optics-2 | 6.0687 | 1.9301 | 3.1 | 3.962e-14 |
| `scf-core_4.py` | scf-core-4 | 0.017958 | 0.008218 | 2.2 | 2.776e-17 |
| `topology_3.py` | topology-opt-3 | 2.618 | 1.299 | 2.0 | 1.769e-13 |
| `wannier_1.py` | wannier-1 | 64.836 | 6.135 | 10.6 | 3.303e-08 |

## Not covered

Left out on purpose, since a recent sweep read them or they are vendored: `sctk/` and
`superconductivity.py` (four sweeps), `ultracelltk/` and `ultracell.py` (the eighth),
`dmtk/` and `densitymatrix.py` (the fifth), `keldyshtk/` (the eleventh),
`transporttk/kappa.py` and `kappa_jax.py` (the tenth), `chitk/simplexchi.py` and
`responsewinding.py` (the eleventh), and the vendored `qutecipytk/`.
